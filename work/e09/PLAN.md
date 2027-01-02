# E09 PLAN — first executable loader increment for a three-rank Mistral 5 Flash runtime

Assignment: implement, not plan. This file is the required pre-implementation
record only; the deliverable is executable C++ under `work/e09/src` and
`work/e09/tests`.

## 1. Current full path and cost

Nothing in the tree loads Mistral 5 Flash. `reference-v8/kernels/runtime/src/loader.cpp`
(2279 lines) is a DeepSeek-V4.1-Flash loader: fixed geometry constants
(`kHidden=5120`, `kLayers=40`, `kExperts=384`), `TensorRef` descriptors that
carry only a post-mmap `ptr` plus `axis/rows/cols/row_off/col_off`, and a
`split32_extents` row split. It has no notion of a published file range, no
safetensors header parser, no scale-tensor pairing, and no completeness check.
The Mistral 5 Flash checkpoint is a different model with a different structure:

| property | v8 loader assumption | Mistral 5 Flash published reality |
|---|---|---|
| tensors | a few hundred | 77432 |
| shards | one | 13 (`consolidated-000NN-of-00013.safetensors`) |
| payload | 258 GB total, no header parser | 258257436246 bytes, headers only in this cycle |
| layer naming | dense `layers.N` | megatron sublayer index into a 92-char hybrid pattern |
| dtypes | BF16/F32/F8/I8/E8M0/I64 | BF16 (1619), F32 (37), U8 (75776) |
| experts | 384, w1+w2 BF16 | 512, MXFP4 `w1`/`w2` + UE8M0 scales, no gate/up |

So the path today is: *no path*. The cost of the missing first increment is
that every downstream claim (sharding, residency, TTFT, decode) has no
executable basis on this checkpoint.

## 2. Work to remove

1. No parsed, validated published-tensor table.
2. No name -> operation binding; the published grammar is 90 templates.
3. No checked range -> rank-local byte span mapping.
4. No completeness proof that binding covers *every* published tensor.
5. No failure behaviour for short reads, malformed headers, or unsupported
   states.

## 3. Assumptions (each falsifiable, each checked by code)

- A1. `layers.N` indexes the 92-position `hybrid_layer_pattern`; only group
  leaders are materialised. Checked: pattern group leaders == published
  prefixes (56 == 56, symmetric difference empty).
- A2. `'*'` sublayers are the DSA/MQA mixers, `'M'` are GDP mixers, `'-'`
  are standalone dense-FFN sublayers, `'E'` positions are folded into the
  preceding mixer prefix and publish nothing. Checked by A1 plus per-prefix
  tensor census.
- A3. `dsa.sharing == "full"` exactly at the `'*'` positions. Checked.
- A4. MXFP4 transport is `uint8 (E,N,K/2)` weights with linear `uint8`
  `E8M0 (E,N,K/32)` scales, block 32 along the unpacked last axis, `w1` only
  (no gate/up). Source: `cycle/public/official-mxfp4_routed_experts.txt`.
- A5. Dense FFN is non-gated `w1` column-parallel + `w2` row-parallel.
  Source: `cycle/public/official-mlp.txt`.
- A6. Absolute file offsets are dtype-aligned. Checked on all 77432 tensors
  (zero violations).

## 4. Conditional end-to-end opportunity

This increment does not make anything faster; it makes the rest of the program
executable. Its value is that a 258 GB, 13-shard, 77432-tensor checkpoint gets
a checked, complete, per-rank byte map, so the next increment (a real fetch +
one kernel) starts from a verified base instead of a guess.

## 5. Counterargument

A loader could be considered "just plumbing". The counterargument is that the
plumbing *is* where the lossless levers live: 221.6 GB of the 258 GB is MXFP4
expert payload, and whether that payload can be read as rank-local native spans
without repacking decides whether expert-parallel, hot-row caching and
speculative verification are even expressible. A wrong stride or a silent
repack is a correctness bug that no benchmark would catch.

## 6. Minimal disproof

If the published name/shape grammar cannot be bound exhaustively from
`params.json` alone, the completeness check fails and this increment is
wrong. Concretely: build the expected name set from the spec and require
set equality with the published set. Expected 77432; any mismatch is a
disproof.

## 7. Exactness

No weight byte is read, invented, reordered, re-quantised or repacked. Spans
are byte ranges in the published file. Scale bytes stay in published linear
E8M0 layout; no CuTe/MMA swizzle is applied. Binding is not enabling: the
loader emits descriptors and never turns on a component.

## 8. Independent validation

- Real headers: full census on all 13 published headers (headers only).
- Synthetic fixtures: same loader, real payload bytes, real fetch, real
  numeric operation, compared against an independent whole-tensor read.
- Negative controls: each failure mode must produce its own status code and
  publish nothing.

## 9. Future isolated hardware protocol

Not in this increment and not authorised here. When a fetch path exists, the
protocol is: mmap the shard, take the span's `file_off` plus `run_stride`
indexing, register the region once, never repack. A column split costs
`run_count` preads and zero extra work under mmap; that difference must be
measured, not assumed.

## 10. Retention and fallback

Add-only source patch (new files, zero edits to existing engine sources), so
there is nothing to roll back inside the engine. Fallback if the binding
grammar is wrong: the loader is inert until a caller invokes it.

## 11. Out of scope, explicitly

Vision binding (published, 276 tensors, declared UNUSED), runtime kernels,
placement search, timing, any hardware or package change, any network.
