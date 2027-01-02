# ME1 REPORT — four-track checkpoint coverage test

Assignment: E1 critical, work/me1 only, core 10, one job, bounded files. Inputs read
only: cycle/public (P), cycle/e09 ML5 loader sources (M), cycle/e08, cycle/e10,
cycle/e11, cycle/d65, review/reference-v8/kernels (V), plus the common briefs.
No network, no hardware, no services, no listeners, no installs, no Cargo/HIP, no
upstream code executed, no model payload read, no disk search for models, no
writes outside work/me1, nothing committed.

## 1. Outcome

An executable, source-backed coverage test now reconciles four candidate
checkpoint tracks against the sources that would have to consume them. It runs
36 checks: 0 failed, 3 coverage gaps, 1 unresolved track identity.

Three tracks reconcile exactly against their own contract; the fourth cannot be
identified from the supplied inputs and is reported fail-closed rather than
merged into another track. No track reaches payload, and the test says so for
each of them with the source rule that stops it.

## 2. Artifacts and command

| file | role |
|---|---|
| PLAN.md | plan written before implementation |
| coverage_test.py | orchestrator: runs all tracks, cross-track identity, report |
| srcrules.py | source-text helpers; every extracted rule keeps a file:line |
| track_ml5.py / recon_ml5.py | native Mistral: expected table, parsing, reconciliation, fail cases |
| track_gguf.py / recon_gguf.py | OBLITERATUS GGUF: header parser, pinned contract, fail cases |
| track_ds.py / recon_ds.py | DeepSeek stock + drafters: v8 grammar, binder, constants, fail cases |
| run.sh | exact command, limits, checksums |
| report.json | machine-readable result (deterministic across runs) |
| SHA256SUMS | digests of every artifact |

Exact command: `./run.sh` — `ulimit -c 0`, `ulimit -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/me1`, then
`flock -x <cycle>/limits/10 taskset -c 10 python3 coverage_test.py`.
Last run: exit 0, 36 checks, report.json 47,070 bytes, one job, no scratch
beyond the artifacts. Two consecutive runs produced a byte-identical
report.json (sha256 59fd918f5ec648a85a35d17dbf3225b8ff7fa6bc76aef3cd55fd47a5fce68ac3).

## 3. Per-track reconciliation

| | DeepSeek stock (+drafters) | native Mistral (ML5) | OBLITERATUS NemoChonk GGUF | Spellbreak |
|---|---|---|---|---|
| container | safetensors index | safetensors headers | GGUF v3 | — |
| expected shards | 48 (+4 dfly2, +2 dspine2) | 13 | 6 text + 1 mmproj | — |
| shards supplied | 0 | 13 (header-only) | 7 (header-only) | — |
| declared tensors | 96,085 / 2,392 / 2,456 | 77,432 | 1,348 + 277 | — |
| declared bytes | 510,286,023,000 / 8,847,248,264 / 8,335,528,876 | 258,257,436,246 | 248,561,258,828 + 3,430,520,832 payload | — |
| verified stage | index only | spec + headers + derived binding | header parse + structural admission | none |
| blocked at | no HMIDX/manifest, no headers | payload (loader refuses header-only) | payload + no GGUF consumer | identity |
| verdict | reconciled, 3 gaps | reconciled | reconciled | UNRESOLVED |

### 3.1 native Mistral (ML5 / NemoChonk Flash) — reconciled exactly

The expected table was re-derived from `hm_ml5_loader.cpp:290-625` and matched
the published headers on every field: 77,432 expected, 77,432 published, 0
missing, 0 extra, 0 dtype mismatches, 0 shape mismatches. Per shard, the 13
header captures match the index `weight_map` name sets exactly (6,090 … 2,862
entries per shard). Weight/scale pairing (`scale cols == weight cols / 16`,
`hm_ml5_loader.cpp:920`) has 0 problems.

Census: 77,156 bound, 276 published-but-unused (the whole vision tower),
0 unsupported. Ownership: 75,776 expert-split, 649 replicated, 600 row-split,
131 column-split, 276 unused. 52 operations are bound; the 15 vision operations
are declared UNUSED by this increment and `bind_all` refuses to enable vision at
all (`hm_ml5_loader.cpp:890-892`). Structural grouping: 56 groups (52
mixer-anchored — 40 GDP, 12 MQA — plus 4 standalone dense sublayers), 36 of
which carry a MoE sublayer.

Limits, each with its source line: 64 MiB header, 8,388,608 expected tensors,
ranks 1..8, tensor rank ≤ 4, dtypes BF16/F32/U8, expert dims divisible by 32 and
even, scale columns = weight columns / 16, GGUF magic rejected outright. The
narrowest split unit in the published geometry is 8
(`layers.5.attention.indexer.wq_b.weight`), so the rank ceiling from split units
is 8, which equals the loader's own cap.

Stage: 0 spec VERIFIED, 1 headers VERIFIED, 2 binding DERIVED, 3 spans NOT
VERIFIED HERE, 4 payload UNAVAILABLE — every supplied capture is header-only, so
`fetch` returns `ST_ERR_STATE` by design (`hm_ml5_loader.cpp:1283`).

### 3.2 OBLITERATUS NemoChonk GGUF — reconciled exactly

All seven captures parse and satisfy the pinned contract in
`obl_gguf_manifest.hpp`: `split.count` 6, `split.tensors.count` 1,348, shard 0
declares `nemochonk` and shards 1..5 declare no architecture (the native-layout
placement rule), `nemochonk.block_count` 52, context 1,048,576, and the six data
offsets equal the pinned values exactly.

Census from the declared dims: text 506 BF16 + 770 F32 + 72 MXFP4 = 1,348 with
32,500,875,264 + 439,603,532 + 215,620,780,032 bytes; mmproj 212 BF16 + 65 F32 =
277 with 3,358,064,640 + 72,456,192 bytes. All 72 routed MXFP4 slabs are pinned
to the right shard and data-section offset (15/15/15/15/12/0) with the pinned
shapes and 2,994,733,056 bytes each. Zero splicing holds: no `mtp*`, `.mtp`,
`_mtp`, `-mtp`, `nextn` or `blk.52*` identifier appears in any tensor name or
metadata key.

Payload: all seven captures are header-only — file size equals the pinned data
offset, 0 payload bytes present, 19,284,064 bytes supplied against a declared
248,580,531,456-byte text total. Parser caps are far from binding (max tensor
name 30 of 256 bytes, max dims 4 of 4, kv counts 64 and 3 of 16,384).

### 3.3 DeepSeek stock and its two drafters — reconciled, with three gaps

The v8 runtime does not read safetensors. It reads a per-rank HMIDX binary (magic
`HMID`, 128-byte header, 64-byte section records, 152-byte tensor records) plus
a JSON manifest whose sections are text/mtp/vision/dfly/dspine2
(`transport/include/halomesh_hmidx.h`, `loader.cpp:794-949`). No HMIDX, no
manifest and no shard file is in the supplied inputs, so the track is verifiable
only at the published index and at the loader's closed name grammar.

Grammar coverage, extracted from `resolve_layout` (`loader.cpp:425-676`): of
96,085 published names, 96,081 are bindable and 4 are not —
`layers.{1,14}.engram.embed.{weight,scale}`. The same 4 names are the only ones
the binder never fetches. They are the Engram table, which the engine consumes
through separate files instead (`engine.cpp:1093`); that is a coverage gap in
the manifest path, not a defect.

Geometry: 19/19 v8 constants match the published ds-stock config (hidden 5120,
vocab 129,280, 40 layers, 64 heads, head dim 512, q-lora 1280, o-lora 1024,
8 o-groups, MoE inter 2304, 384 experts, hc mult 4, index heads 32 / dim 128 /
top-k 512, top-k 6, window 128, 3 MTP layers, 128 MTP experts, MTP top-k 3);
10/10 dspine2 constants and 2/2 dfly constants match the published drafter
configs. Engram layer ids {1,14}, compressed vocab 99,092 and max n-gram 4 all
match. The supplied Engram token map validates: 517,120 bytes, 129,280 entries,
99,092 distinct values, none out of range.

Drafter tables: the name sets required by `dfly_table` and `dspine2_table`
equal the published indexes exactly — 2,392 and 2,456 names, 0 missing, 0 extra.
Note the prefix asymmetry the tables encode: dfly keys carry `model.`, dspine2
keys do not, and both published checkpoints match their own table.

### 3.4 Spellbreak — UNRESOLVED

No supplied artifact names this track: no index, header, config, manifest or
source in P, e08, e09, e10, e11, d65 or V. The test therefore refuses to
classify it and reports it as an unresolved track rather than folding it into
DeepSeek stock. What would resolve it: a checkpoint index or header capture, a
params/config file carrying its geometry, and the source that consumes it.

## 4. Fail cases and controls (11 executed)

| case | mutation | result |
|---|---|---|
| ML5-F1 | drop the 7th header capture | detected: 6,276 expected tensors go missing (ERR_MISSING rule) |
| ML5-F2 | declared ranges exceed payload | detected; supplied captures are header-only and reported as such |
| ML5-F3 | mtp.n_layers=0 / MTP published as a trunk sublayer / MTP publishes wide-residual glue | all three detected (extra 2,072 / missing 2,068 + extra 2,068 / extra 1) |
| ML5-NEG | the derived table itself treats MTP as trunk | detected: the reconciliation fails, so the check discriminates |
| GGUF-F1 | drop text shard 3 | detected: shard count, split.no and pinned data offsets all break |
| GGUF-F2 | admit header-only captures as payload-complete | rejected; a checker trusting the pinned total instead of the observed size would admit it |
| GGUF-F3 | inject `blk.52.*` + a `nextn` key, and block_count 53 | detected by the splicing rule and by the block-count rule |
| GGUF-NEG | same injection with the splicing rule disabled | passes with the rule off, so the rule is the discriminator |
| DS-F1 | drop one dfly2 shard from the index | detected: required dfly_table names go missing |
| DS-F2 | header-only | NOT APPLICABLE — no shard header exists at all; the equivalent gap is F1 |
| DS-F3 | publish `mtp.0.*` as `layers.40.*` | grammar accepts it; only the binder's kLayers bound rejects it (801 names) |

Two cross-container checks make the tracks non-interchangeable: the ML5 loader
refuses a GGUF shard (`GGUF container rejected`), and the GGUF parser refuses a
safetensors capture (`bad_magic`).

## 5. Findings the coordinator should act on

1. **No supplied runtime binds GGUF tensor names.** The ML5 loader rejects GGUF
   magic outright and the v8 loader reads HMIDX. Track D therefore has a parser
   and an admission contract but no consumer.
2. **`resolve_layout` does not bound-check the layer index** (`loader.cpp:520-527`
   parses it with `atoi`). A misclassified MTP block published as `layers.40.*`
   passes the manifest gate; only the binder's `kLayers` bound would catch it.
   This is a cheap hardening: reject `L >= kLayers` (and `M >= kMtpLayers`) at
   parse time.
3. **The text MTP block is bound only when no external drafter is loaded**
   (`loader.cpp:1743` with `runtime_internal.hpp:1043`). With dfly2 or dspine2
   present, the published `mtp.*` tensors are not consumed, which changes what a
   converted checkpoint must carry.
4. **The Engram table is outside the manifest path.** Four published names have
   no binding and no grammar entry; they must become the two Engram layer files
   the engine requires, and the token map that ships with v8 already validates.
5. **Every supplied capture is header-only.** For ML5 that is a hard stop by
   design; for GGUF it means the pinned totals cannot be checked against bytes
   and strict admission has nothing to bind a trusted size to.

## 6. Exact next dependency, per track

- **DeepSeek stock**: (a) the sharder that emits `rank{r}.hmidx` + JSON manifest
  + section files from the published safetensors — named as `ops/shard_model.py`
  by `halomesh_hmidx.h:4` and absent from the inputs; (b) the Engram table
  conversion for the four unbound names; (c) one published shard header capture
  so dtype/shape/offset/alignment can be checked at all; (d) a decision on the
  text MTP block given finding 3.
- **native Mistral**: (a) published payload for at least one shard, otherwise
  stage 4 stays refused; (b) the E10 D1–D5 decisions and the E11 eleven unnamed
  choices; (c) a vision binding or an explicit decision to ship without it.
- **OBLITERATUS GGUF**: (a) the real shard files; (b) independently trusted file
  sizes (or the opt-in exact-total flag) for strict admission; (c) a GGUF
  consumer, since no supplied runtime binds `blk.N.*` names.
- **Spellbreak**: any artifact that identifies the track.

## 7. Evidence level and what this does not show

Counts, byte totals and name sets only. No timing, no tok/s, no prefill, no TTFT,
no concurrency, no GPU, no RDMA, no inference parity, no payload validation. The
evidence level is L1/L2: source-derived rules reconciled against real published
metadata on the host. Nothing here qualifies above L2, and no speed claim is made
or supported.

Limits of the method, stated so a reviewer can attack them first:

- the ML5 expected table is my reading of `build_expected`; it is validated by
  exact agreement with all 77,432 published entries, but the loader itself was
  never executed;
- the v8 binder-literal extraction is a union over conditional branches
  (compressor, indexer and scale branches), so "fetched" means "fetched on some
  branch";
- the drafter required-name sets were expanded by hand from `dfly_table` and
  `dspine2_table` and are validated only by exact set equality with the
  published indexes;
- the fail cases are structural mutations on parsed metadata, not end-to-end
  loader runs;
- "Spellbreak" may exist outside the assigned inputs; this report can only say
  that no assigned input identifies it.

## 8. Blockers

Track B has no identifying artifact. Beyond that, no blocker stops this lane: the
three identified tracks reconcile, and their next dependencies are named above.
Nothing here is an approval; the mandatory paired independent review is still
outstanding.
