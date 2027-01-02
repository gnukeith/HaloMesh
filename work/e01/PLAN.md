# E01 - portability / architecture lead: Mistral 5 Flash (422B-A24B) inventory and 3-rank placement

[Local workflow details omitted.]
Inputs used: `../reference-wave8`, `../reference-v8` (read-only), `cycle/public/`
(official implementation text + the 13 native Mistral safetensors headers +
`consolidated.safetensors.index.json` + `params.json`). `cycle/public/gguf` ignored.
Not read: `ds-stock-model.safetensors.index.json` (outside my named inputs),
every patch/review file in `review/`, and the `a62`/`d57` sibling directories.

## 1. Current full path and cost

Target under study: **Mistral 5 Flash**, advertised "422B total / 24B active",
MXFP4 routed experts + BF16 trunk, 13 `consolidated-*.safetensors` shards,
`params.json` says `n_layers: 92`.

Engine actually supplied (`reference-wave8/kernels/runtime/src/runtime_internal.hpp`):
`kHidden 5120, kVocab 129280, kLayers 40, kHeads 64, kHeadDim 512, kExperts 384,
kTopK 6, kMoeInter 2304, kEngramLayers {1,14}, kMtpExperts 128` and a
name-and-shape-hardcoded `resolve_layout()` in `loader.cpp`.
**That is a different architecture** (matches `ds-stock-config.json`, not
`params.json`). So the engine as supplied cannot load this checkpoint, and every
number below is a placement study for a *future* target, not a measurement of the
running system. This is a hard dependency I flag rather than resolve.

Cost of the path I am asked to account for: 258,257,436,246 checkpoint bytes.
Per decode step every executed weight is read once; the trunk is not amortizable
over batch, only the routed experts are.

## 2. Work to remove

Nothing in the engine (no engine edits allowed). What I remove is *guesswork*:
- "422B" taken as a byte budget (it is a parameter count, and it is not the
  whole checkpoint).
- "92 layers" taken as 92 weight-bearing layers (it is 92 *sublayers*; only 56
  checkpoint groups exist and they collapse to 52 executed blocks).
- "MXFP4 model" taken as 0.5 B/param everywhere (the trunk is BF16 with **zero**
  scale tensors in this checkpoint).
- TP=3 assumed legal (40 GDP heads and 32 MQA heads are not divisible by 3).

## 3. Assumptions

A1. `hybrid_layer_pattern` (92 chars) enumerates sublayers; a block is one mixer
sublayer plus, if the next sublayer is `E` or `-`, that FFN sublayer. Derived
from the data (the 36 `E` sublayers own no tensors; their MoE tensors are stored
under the *preceding* mixer's index) and consistent with
`map_ml5_weight_name()`'s `sublayer_blocks[]` indirection.
A2. A block executes exactly once per forward pass, so 92 sublayers execute per
step: 52 mixers + 40 FFNs.
A3. KV element size 1 byte (MQA + indexer) because `dsa.fp8_kv_cache` and
`dsa.fp8_indexer` are true; MTP KV is BF16 because `mtp.dsa.fp8_kv_cache` is
false. Reported both ways.
A4. GDP recurrent state = 40 heads x 64 x 128 per layer plus a 3 x 28160 conv
state, per sequence, independent of sequence length. The exact
`state_shape()`/`state_dtype()` live in `gdp.py`, which is **not** in my inputs,
so state bytes are reported as a range, not a number.
A5. DRAM bandwidth is *not* assumed. I report bytes/step and only convert to
tok/s under an explicitly labelled, unmeasured bandwidth placeholder.

## 4. Conditional end-to-end opportunity

If (and only if) the trunk were readable once per step and the batch were large,
decode cost per token would approach the routed-expert cost alone. The conditional
opportunity is therefore: *quantify the floor that the BF16 trunk imposes*, so
nobody spends the cycle chasing a 3x that the trunk forbids. The counterargument
to my own pessimism: 3 nodes x 256-bit LPDDR5X could exceed my placeholder, and a
large batch amortizes the trunk. I therefore report the trunk amortized over
batch B explicitly instead of asserting a wall.

## 5. Minimal disproof

The accounting tool must fail loudly if any of these is wrong:
- `sum(tensor bytes) != index metadata.total_size`
- a tensor in a header is missing from the index, or the reverse
- a header's data ranges are not contiguous/non-overlapping
- an expert's packed U8 shape is not exactly half the logical shape implied by
  `params.json` (`expert_latent_dim 1536`, `expert_hidden_dim 7168`)
- a scale tensor is not `logical_cols / 32` wide
- 56 checkpoint groups do not map to 52 blocks with exactly 4 two-group blocks
- executed sublayers != 92

## 6. Exactness

Integer byte arithmetic only. No floating point in any byte total. All per-rank
numbers are exact partitions of exact byte counts, so the three ranks' bytes sum
to the checkpoint total. Ideal vs finite precision: this lane touches no
arithmetic, only storage and traffic, so there is no precision claim to make -
except that native formats are preserved bit-for-bit by construction (the
partition only slices byte ranges).

## 7. Independent validation

`REPORT.md` carries the command, the SHA-256 of the tool and of its JSON output,
and the invariant list with pass/fail. A reviewer can re-run the tool against the
same read-only headers and must get the same bytes. The negative control is a
deliberately wrong inventory (92 weight-bearing layers, 3 matrices per expert,
MXFP8 trunk, tied embeddings, 422B x 2 bytes) that the invariants must reject.

## 8. Future isolated hardware protocol (not authorized now)

On the cluster, with owner approval, measure: (a) achievable read bandwidth per
node with a pure streaming read of a 1 GiB buffer; (b) RDMA all-reduce latency
and bandwidth for a 33,792-byte payload (the 3-stream wide residual); (c) the
union-of-experts count per layer for a real 8-token batch, which is the only
number in this report that routing skew can move. Nothing else in this lane
needs hardware.

## 9. Retention and fallback

Retain: the tool, its JSON output, the block map, and the negative control.
Fallback if the checkpoint is not the intended target: the same tool runs against
any safetensors header set; the role classifier is regex-driven. If the intended
target is the architecture the engine already implements, this lane's numbers are
moot and the honest report is "wrong checkpoint supplied" - that is a finding,
not a failure, and I will state it as such.

## 10. Unverified / unknown

- Exact GDP state shape and dtype (in `gdp.py`, not supplied).
- Whether the MTP block keeps a full-length KV cache (it has its own indexer and
  `fp8_kv_cache: false`, which suggests yes, but no cache policy is in my inputs).
- Real routing skew, hence the real union-of-experts per layer per batch.
- Achievable per-node bandwidth.
- Whether `output.weight` is read once or once per MTP draft token in the
  intended serving stack (both are reported).