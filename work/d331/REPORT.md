# D331 report: exact NemoChonk GGUF MXFP4 expert byte layout

## Bottom line

- **Verified (L1 header proof + L2 synthetic byte test):** `heads/0..5` are
  independent GGUF v3 split headers for the six trunk shards of
  `OBLITERATUS/NemoChonk-Flash-422B-A24B-OBLITERATED-GGUF` at revision
  `c6d17ad5429a9aa29b7e0e7808e4c2673e24c2e6`. All 1348 tensor records, split
  keys, offsets, shapes, dtypes, and header hashes match
  `layouts/gguf-1..6`, `public/gg-api.json`, `public/gg-tree.json`, and the
  supplied upstream text references. No payload bytes were read.
- **Exact MXFP4 contract:** `GGML_TYPE_MXFP4 = 39`, block size 32 elements,
  type size 17 bytes: 1 E8M0 scale byte followed by 16 code bytes. Byte `j`
  of the 16 code bytes holds element `j` in the low nibble and element `j+16`
  in the high nibble. The expert axis is `ne[2] = 512`; each expert slice is
  contiguous and is `5,849,088` bytes. One up+down pair per MoE layer is
  `11,698,176` bytes; across all 36 MoE layers one whole expert is 72 spans,
  `421,134,336` bytes, spread across shards 0 through 4.
- **Direct non-repacked reads do not match the source raw byte layout.**
  They preserve the same scale byte and the same 32 four-bit codes after
  applying the published GGUF block rule, so the conversion is lossless at
  the code/scale level. Reading GGUF code bytes with the source rule
  (low nibble element `2i`, high nibble element `2i+1`) produces the wrong
  element order; it equals the original codes only when codes are invariant
  under that permutation (for example, all codes constant). Source scales
  are a separate `[rows, cols/32]` array; GGUF interleaves the scale byte
  before each group's 16 code bytes.
- **First unsupported device operation:** in the supplied upstream graph the
  first operation consuming `ffn_up_exps`/`ffn_down_exps` is
  `GGML_OP_MUL_MAT_ID` on `GGML_TYPE_MXFP4`. `llama-model-loader.cpp` builds
  `ggml_mul_mat_id_ext` for that op and asks
  `ggml_backend_dev_supports_op`; the packet contains no backend
  `supports_op` implementation, so native non-repacked MXFP4 device support
  is unproven here. On the storage/DMA side, the whole-expert pair is not a
  single contiguous span: it is 72 spans with 71 gaps across 6 shard files
  (first gap after span 0 is `2,988,883,968` bytes), and offsets require
  64-bit addressing (max end `41,951,295,712`; first expert-0 span above
  `2^32` is span 2, layer 4 up, at `6,008,649,952`).

## Inputs and binding

- Input root:
  `Q/nemo-c6d17ad5` with
  `Q=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`.
- `sha256(manifest.sha256) =
  a834fadbbb25ce5fe869487e765638723b2fd0f828a87ff3ff342d252ff3170d`.
- Manifest verification checked all 46 listed files and all matched.
- No payload, no upstream code execution, no network, no hardware, no target
  access, no credentials, no approvals, no edits outside `work/d331`.
- `heads/0..5` are header-only files: each file size equals its parsed
  `data_offset`; bytes from `header_end` to `data_offset` are zero padding.
  `payload_bytes_read = 0` in every case. `heads/6` is the mmproj header and
  was not parsed, as assigned.
- `general.alignment` is absent from all six headers; upstream
  `GGUF_DEFAULT_ALIGNMENT = 32` was used and matches every `layouts` start.

### Header and shard table (observed)

| Part | Header file | File bytes = data offset | Header end | KV | Tensors | Shard bytes | Dtypes | Padding | Header sha256 |
|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | `heads/0` | 19,183,840 | 19,183,812 | 64 | 15 | 44,940,179,680 | MXFP4 15 | 0 | `09a61ef68e8a08230fda837475a03774bc8c5b50525da9f572d646a5f5367881` |
| 1 | `heads/1` | 1,248 | 1,217 | 3 | 15 | 44,920,997,088 | MXFP4 15 | 0 | `b89acae76107bc3cc769d6c601a47546c72714b9c1b28c858d5b1dafbb542bf9` |
| 2 | `heads/2` | 1,216 | 1,215 | 3 | 15 | 44,920,997,056 | MXFP4 15 | 0 | `41acd729fcab977808b72f51e691ad89cc10eeb1eda2e91c2ca8078d19cc7a07` |
| 3 | `heads/3` | 1,248 | 1,217 | 3 | 15 | 44,920,997,088 | MXFP4 15 | 0 | `415da2a493a1ddda3118fe6d52a559a45079a1a135ed6b595207fdf998f87aae` |
| 4 | `heads/4` | 26,496 | 26,477 | 3 | 439 | 44,949,424,480 | MXFP4 12, F32 262, BF16 165 | 2,260 | `337d6c28653be581d3be3bddd4a0acb85875b2e476bd9d0ba6af1eace2d28667` |
| 5 | `heads/5` | 51,584 | 51,582 | 3 | 849 | 23,927,936,064 | BF16 341, F32 508 | 4,736 | `3642cdbd0159e1f0b33c7a08ef647a8b2f3b92c5f773e90a5a4c3f7c19a60fb2` |

Cross-checks that passed:

- Total tensors: `15+15+15+15+439+849 = 1348`, unique names, split keys
  `split.no = 0..5`, `split.count = 6`, `split.tensors.count = 1348`.
- Dtype totals: F32 770, BF16 506, MXFP4 72. Total logical elements
  `422,234,747,987` equals `public/gg-api.json` `gguf.total`. Total tensor
  bytes `248,561,258,828`; six shard sizes sum to
  `248,580,531,456 = gg-api.gguf.totalFileSize`. `usedStorage =
  252,011,070,720` equals trunk plus mmproj size `3,430,539,264`.
- `gg-api.json` and `gg-tree.json` agree on all 11 sibling sizes and all LFS
  SHA-256 values; trunk shard names, sizes, and LFS hashes match.
- Metadata: `general.architecture = nemochonk`,
  `nemochonk.block_count = 52`,
  `nemochonk.context_length = 1048576`, `nemochonk.expert_count = 512`,
  `nemochonk.expert_used_count = 10`,
  `nemochonk.expert_feed_forward_length` has 36 entries equal to 7168 and
  the rest zero, `nemochonk.moe_latent_size = 1536`,
  `tokenizer.ggml.tokens` count 262144, `bos = <s>` (id 1), `eos = </s>`
  (id 2), matching `gg-api.json`.
- Observed `general.file_type = 32`. Upstream constants define
  `MOSTLY_BF16 = 32` and `MOSTLY_MXFP4_MOE = 38`; `conversion-base.py`
  would select 38 when `_is_mxfp4` is true. This is a published metadata
  detail, not an expert layout mismatch. The file-type switch in
  `llama-model-loader.cpp` does not have a `GGML_TYPE_MXFP4` case; the
  published `general.file_type` overrides the guessed type.
- `layouts` field `payload` is the sum of tensor byte sizes, not always
  `shard_bytes - data_offset`: parts 4 and 5 have 2,260 and 4,736 bytes of
  inter-tensor 32-byte alignment padding. All tensor offsets match
  `data_offset + rel_offset`, all spans are aligned and non-overlapping,
  each part starts at relative offset 0, and each data area ends exactly at
  the shard end with no trailing bytes.

## MXFP4 expert view

### Published block and geometry

- Block: 17 bytes = `[scale][code0..code15]`.
  - `scale = block[0]`, one E8M0 biased exponent per 32-element group.
  - For `j = 0..15`: `codes[j] = block[1+j] & 0x0f`,
    `codes[j+16] = (block[1+j] >> 4) & 0x0f`.
  - Source compressed-tensors group: 16 packed bytes plus separate scale,
    where source byte `i` has element `2i` low and `2i+1` high.
  - Upstream comment states both sides index `ggml` `kvalues_mxfp4` order,
    `ggml` doubles the kvalues and halves the scale, so the numeric value is
    the same. No E2M1 numeric table is present in the packet, so this view
    keeps 4-bit codes raw and lossless.
- Up projection `blk.{L}.ffn_up_exps.weight`: GGUF dims
  `[1536, 7168, 512]` = cols 1536, rows 7168, experts 512.
  48 groups/row, row bytes `48 * 17 = 816`, expert bytes
  `7168 * 816 = 5,849,088`.
- Down projection `blk.{L}.ffn_down_exps.weight`: GGUF dims
  `[7168, 1536, 512]` = cols 7168, rows 1536, experts 512.
  224 groups/row, row bytes `224 * 17 = 3808`, expert bytes
  `1536 * 3808 = 5,849,088`.
- Both projections: `344,064` groups per expert, tensor bytes
  `512 * 5,849,088 = 2,994,733,056`.
- Addressing:
  - `expert_file_offset = data_offset + tensor_rel_offset + expert_id * 5,849,088`
  - `group_file_offset = expert_file_offset + row * row_bytes + group * 17`
  - `expert_id` in `[0, 511]`; `row` in `[0, rows)`; `group` in
    `[0, groups_per_row)`.
- 36 MoE layers:
  `[3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 27,
  28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49]`.
  72 MXFP4 tensors: parts 0..3 each have 15; part 4 has 12; part 5 has none.
- Whole expert across all layers: 72 spans, 36 pairs, `421,134,336` bytes.
  Example boundary spans:
  - expert 0 span 0, layer 3 up, part 0: file offset `19,183,840`, end
    `25,032,928`.
  - expert 0 span 1, layer 3 down, part 0: file offset `3,013,916,896`,
    end `3,019,765,984`.
  - expert 0 span 71, layer 49 down, part 4: file offset `32,942,090,112`,
    end `32,947,939,200`.
  - expert 511 span 0, layer 3 up, part 0: file offset `3,008,067,808`,
    end `3,013,916,896`.
  - expert 511 span 71, layer 49 down, part 4: file offset `35,930,974,080`,
    end `35,936,823,168` (end of part 4's last MXFP4 tensor).

### Direct read versus source layout

- Lossless bit mapping: source `(scale, packed[16])` to GGUF block is
  `block = [scale] + [codes[j] | (codes[j+16] << 4) for j in 0..15]`;
  decoding GGUF returns the same 32 codes and scale. All 256 scale bytes and
  all 16 code values round-trip bit-exactly.
- Negative control: applying the source nibble rule directly to GGUF code
  bytes returns element order `[codes[0], codes[16], codes[1], codes[17],
  ..., codes[15], codes[31]]`, which differs from `[codes[0..31]]` on the
  asymmetric test pattern. It matches only for patterns invariant under that
  permutation, such as constant codes. So direct non-repacked reads do not
  match the source raw byte layout; they match the source semantics only
  through the GGUF block mapping above.
- Tie signs and range controls: signed zero codes `0x0` and `0x8`, and
  opposite-sign equal-magnitude pairs `0x1/0x9`, `0x3/0xB`, `0x7/0xF`,
  survive at both low and high nibble positions without sign movement.
  Raw scale byte 255 is preserved by the lossless view; the optional numeric
  E8M0 helper rejects 255 as NaN/out of finite range. `scale_value(0) =
  2^-127`, `scale_value(127) = 1`, `scale_value(254) = 2^127`; scales
  `-1`, `256`, code `16`, and wrong block lengths are rejected.

## First unsupported device operation

1. **Compute path:** `nemochonk.cpp` creates
   `ffn_up_exps = {d, f, n_expert}` and `ffn_down_exps = {f, d, n_expert}`
   and passes both to `build_moe_ffn`. In the supplied loader text,
   `GGML_OP_MUL_MAT_ID` builds `ggml_mul_mat_id_ext(ctx, w, b, ids, s,
   nullptr)` and calls `ggml_backend_dev_supports_op(dev, op_tensor)`.
   Therefore the first device operation that must accept the native
   non-repacked `GGML_TYPE_MXFP4` expert weight is
   `GGML_OP_MUL_MAT_ID`. The packet has no backend `supports_op`
   implementation, so support on any target device is not established here.
   `llama-context.cpp` `sched_copy_experts` also only recognizes
   `GGML_OP_MUL_MAT_ID` nodes and copies expert slices using
   `src->nb[2]`, confirming the contiguous expert stride.
2. **Storage/DMA path:** one whole-expert pair across all layers is 72
   disjoint spans in 6 shard files. The first span transition (expert 0
   span 0 to span 1) is separated by `2,988,883,968` bytes; there are 71
   gaps total. A single contiguous device read or DMA of the whole pair is
   therefore not supported by the published layout. All offsets fit in
   64 bits; the maximum end is `41,951,295,712`, and the first expert-0 span
   above 32-bit offset range is span 2 at `6,008,649,952`.

## Executable artifact and commands

Files in `work/d331`:

| File | Role | SHA-256 |
|---|---|---|
| `PLAN.md` | plan and falsifier | `ad13de3ed007deca020a1d9f6938dea9d9b4de4a125d06bd2c0cd5a9ad3aa6bf` |
| `mxfp4_view.py` | header parser, verifier, descriptor generator, validator, lossless codec, CLI | `f224f7746540f3f86b79680e0c0bab9c099eb8271f799adbdfdb3bfc01e70110` |
| `test_mxfp4_view.py` | 5 test methods, synthetic and header-only | `e305fd4bd68c4c9d1fb8dbf68d46b9c7cbc4a0d7e34bf8c396b4675f862f9584` |
| `descriptor-expert-0.json` | 72-span descriptor for expert 0 | `6bc56b41e29a3d84de55ca338db3476072cc89b1706db99d0639b42cd04d76b1` |
| `descriptor-expert-511.json` | 72-span descriptor for expert 511 | `dd6915cd49f3b46f8023256f21267a6eb9801f740f890847ace32f361e1befbb` |
| `verify-summary.json` | output of header/public/layout verification | `7c8d6531fb622df257d7cb4c717c97ef1cd9aff43901cbf739842b31d66e54c3` |

Reproduction commands (run from `work/d331`; all parse/test work was
serialized with the assigned lock 10 and CPU 10, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` set to `work/d331`):

```bash
export NEMO=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/nemo-c6d17ad5
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 \
  taskset -c 10 python3 mxfp4_view.py verify --nemo "$NEMO"
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 \
  taskset -c 10 python3 mxfp4_view.py descriptor --nemo "$NEMO" --expert 0 \
  --out descriptor-expert-0.json
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 \
  taskset -c 10 python3 mxfp4_view.py check-descriptor --nemo "$NEMO" \
  --descriptor descriptor-expert-0.json
NEMO_DIR="$NEMO" flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 \
  taskset -c 10 python3 -m unittest -v test_mxfp4_view.py
```

Observed outputs:

- `verify`: exit 0; manifest 46 files checked; 29 upstream text assertions;
  1348 tensors; 72 MXFP4; 36 MoE layers; `payload_bytes_read = 0`.
- `check-descriptor` for expert 0 and expert 511:
  `{"ok": true, "expert_id": 0, "spans": 72}` and
  `{"ok": true, "expert_id": 511, "spans": 72}`.
- Tests: `Ran 5 tests in 0.356s`, `OK`. Under `/usr/bin/time -v` on CPU 10:
  wall `0.41 s`, maximum RSS `126,288 KiB` (about 123 MiB), exit 0.
- Test coverage:
  1. `test_manifest_headers_layouts_public_upstream`: manifest, all six
     header-only parses, layouts, gg-api/tree, upstream text checks, totals.
  2. `test_descriptor_first_last_expert_per_part_and_all_experts`:
     expert 0 and 511 descriptors, all 512 experts addressable for all 72
     tensors, first and last expert per part, up/down geometry, boundary
     row/group addressing.
  3. `test_codec_lossless_and_direct_read_mismatch`: all 256 scales, all 16
     codes, asymmetric vs constant direct-read negative control, signed zero
     and sign-pair preservation, scale 255 raw vs numeric range rejection,
     malformed block/scale/code inputs.
  4. `test_malformed_and_swapped_spans_rejected`: 24 descriptor mutations
     (whole-span swap, offset/nibble/geometry swaps, wrong part, wrong
     length, cross-expert offset, out-of-range expert, non-MoE layer,
     duplicate/truncated spans, wrong schema/layout/projection/shard field)
     and malformed GGUF headers (magic, version, truncation, extra payload
     byte under header-only guard, bad alignment, huge key length, huge
     array count, bad dtype, zero dimension).
  5. `test_descriptor_json_roundtrip_and_cli_contract`: JSON round-trip,
     out-of-range descriptor construction, row/group bounds rejection.

## Uncertainty, gaps, and integration

- All evidence is L1 header/format proof and L2 synthetic byte simulation.
  No real payload byte was read, so real scale/nibble values and real data
  entropies are unverified. No device, kernel, host model run, or native
  arithmetic parity was performed or claimed.
- The packet does not include the `kvalues_mxfp4` numeric table or backend
  `supports_op` implementations, so numeric E2M1 decode and device support
  are deliberately not asserted. The raw lossless view preserves every
  scale and nibble bit.
- Parent native serialization and earlier native sources were not used.
  `heads/6` (mmproj) was not parsed.
- Coordinator E integration: use `mxfp4_view.py` functions
  `build_model`, `build_descriptor`, `validate_descriptor`, `locate_group`,
  `gguf_block_to_codes`, `source_group_to_gguf_block`,
  `gguf_block_to_source_group`, and the emitted descriptors. The descriptors
  contain 64-bit file offsets, part/shard names and sizes, tensor-relative
  offsets, expert byte offsets, per-projection rows/cols/groups/row strides,
  and the block encoding contract.
- Named next test for coordinator E: validate
  `descriptor-expert-0.json` and `descriptor-expert-511.json` with
  `check-descriptor`, then run the first required device operation,
  `GGML_OP_MUL_MAT_ID` on `GGML_TYPE_MXFP4`, or fail fast if the device
  backend does not support native `block_mxfp4` `MUL_MAT_ID`; separately
  exercise span 0 and span 2 (the first span above 32-bit offset) to prove
  64-bit addressing and non-contiguous gather handling. When real payload
  access is later authorized, read one 17-byte block at expert 0 layer 3 up
  offset `19,183,840` and compare its raw scale/codes against the source
  mapping.

## Red-flag scan and cleanup

- `python3 ~/<local-check> --files
  work/d331/mxfp4_view.py work/d331/test_mxfp4_view.py`: 6 CHECK, 0 HIGH.
  - `mxfp4_view.py:41` `pass`: exception class body, not unfinished work.
    False positive.
  - `mxfp4_view.py:57,60,93` and `test_mxfp4_view.py:256,260`: exact
    header-field reads and truncation negative controls. Justified.
- `python3 ~/<local-check> --system`: only
  the requested `PLAN.md`, `REPORT.md`, and `test_mxfp4_view.py` were
  flagged as summary/test files; they are assigned deliverables. No
  `__pycache__`, temp files, tracked edits, or outside-work edits remain.
  `git status --short` shows only untracked `work/` (containing `work/d331`).
