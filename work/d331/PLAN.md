# D331 plan: exact NemoChonk GGUF MXFP4 expert layout

## Scope and inputs

- Inputs only: `Q/nemo-c6d17ad5` where
  `Q=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`.
- Manifest checked at start: `sha256(manifest.sha256) =
  a834fadbbb25ce5fe869487e765638723b2fd0f828a87ff3ff342d252ff3170d`,
  and `sha256sum -c --quiet manifest.sha256` returned 0.
- Assigned headers: `heads/0` through `heads/5` (six trunk GGUF header-only
  files). `heads/6` is the mmproj header and is not parsed here.
- Source packet: `layouts/gguf-1..6`, `public/gg-api.json`,
  `public/gg-tree.json`, and upstream text references under `public/`.
- No payload reads, no upstream code execution, no network, no hardware,
  no model weights, no edits outside `work/d331`.

## Question and falsifier

Question: what is the exact, lossless byte view of one full MXFP4 pair
(`ffn_up_exps` and `ffn_down_exps`) for one whole routed expert across every
MoE layer of the published six-shard NemoChonk GGUF trunk, and does a direct
non-repacked read match the source layout?

Working hypothesis (to falsify):

1. `heads/0..5` are independent GGUF v3 split headers whose metadata, tensor
   names, dims, types, relative offsets, and header hashes match
   `layouts/gguf-1..6`, `public/gg-api.json`, `public/gg-tree.json`, and the
   upstream NemoChonk tensor declarations.
2. Every routed expert tensor is `GGML_TYPE_MXFP4` (39), block size 32,
   type size 17 bytes: one E8M0 scale byte followed by 16 code bytes, where
   byte `j` carries element `j` in the low nibble and element `j+16` in the
   high nibble of its 32-element group.
3. The expert axis is outermost (`ne[2] = 512`), so each whole expert slice
   is contiguous inside its tensor: `7168*1536/32*17 = 5,849,088` bytes per
   projection, and a full pair is `11,698,176` bytes per MoE layer, over 36
   MoE layers.
4. Direct non-repacked GGUF reads preserve decoded values relative to the
   published GGUF block contract, but they do not match the raw byte layout
   of the parent compressed-tensors source (source low/high nibble pair is
   elements `2i, 2i+1`; GGUF low/high nibble pair is elements `j, j+16`).

Falsifier: reject the hypothesis if any independently parsed header field,
tensor shape/type/offset, layout hash, published size, or upstream tensor
declaration disagrees; if any expert slice is non-contiguous, overlaps,
extends past its shard, or is not addressable by the descriptor; or if a
synthetic adversarial test shows the scale/nibble mapping is not lossless or
mis-addresses boundary experts.

## Work items

1. Write an independent GGUF v3 header parser (stdlib Python, header files
   only, no payload bytes) and dump parsed metadata/tensors.
2. Cross-check `heads/0..5` against `layouts/gguf-1..6`, `public/gg-api.json`,
   `public/gg-tree.json`, and upstream text (`llama-gguf-py` constants/reader,
   `llama-conversion-base.py.txt`, `llama-conversion-nemochonk.py.txt`,
   `llama-src-models-nemochonk.cpp.txt`, `llama-src-llama-model-loader.cpp.txt`).
3. Build a minimal lossless descriptor for one full MXFP4 pair across all
   MoE layers (72 spans, 6 shards) with 64-bit absolute offsets, lengths,
   projection/layer/expert addressing, and block scale/nibble rules.
4. Write an executable test suite using synthetic bytes only: first and last
   expert of each part, adversarial block boundaries, malformed/swapped
   spans, tie signs and out-of-range scale/nibble cases. Prove negative
   controls fail.
5. Determine direct non-repacked read behavior vs source packing, identify
   the first unsupported device operation from the supplied source contract,
   and record reproducible commands, hashes, expected vs observed, cost,
   uncertainty, gaps, integration notes, and named next test for coordinator E.

## Constraints and cleanup

- Run compile/parse/test work under
  `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 taskset -c 10`.
- Set `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, bounded generators,
  memory under 450 MiB, scratch under 100 MiB, TMPDIR inside `work/d331`.
- Keep only PLAN.md, REPORT.md, executable artifact(s), tests, and compact
  evidence outputs in `work/d331`; remove temp files before finishing.
