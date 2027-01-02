# D78 review plan: Mistral 5 Flash native memory accounting

## Scope and isolation

- Role: independent read-only reviewer for department E (portability) / D78.
- Inputs only: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public/flash/*.bin`,
  `cycle/public/params.json`, and supplied official source excerpts under
  `cycle/public/`. Target for critique: `cycle/e01/ml5_account.py` (never execute).
- All writes stay under `work/d78/` in this worktree. CPU checks run with
  `taskset -c 14`, one job, no network, no devices.
- No edits to shared inputs, no execution of supplied code, no deployment.

## Current full path / cost

Native checkpoint is reconstructed from 13 safetensors headers:
- text trunk: 248,341,492,822 B (231.286 GiB; 422.235B logical weights)
- MTP draft layer: 6,521,661,952 B (6.074 GiB; 11.540B logical weights)
- vision tower + adapters: 3,394,281,472 B (3.161 GiB; 1.697B logical weights)
- all tensors: 258,257,436,246 B (240.521 GiB; 435.472B logical weights)

At the requested contexts, per-token text KV is 6,144 B in FP8 (12 sparse
layers x 2 x 256 x 1 B) and 12,288 B in BF16. Exact block-multiple contexts:
8 x 409,600 tokens -> 20,132,659,200 B (18.75 GiB) FP8, 40,265,318,400 B
(37.5 GiB) BF16. 1,048,576 tokens -> 6,442,450,944 B (6.0 GiB) FP8,
12,884,901,888 B (12.0 GiB) BF16. GDP recurrent state is separate and its
state dtype/shape implementation is not supplied in the excerpts.

## Work to remove / falsify

- Any account that treats the 422B / 24B README labels as including MTP or
  vision, or that treats logical active parameters as resident bytes.
- Any KV count that omits the 12 sparse MQA layers, treats the 1 KV head as
  32 heads, or uses decimal GB as GiB.
- Any claim of exact GDP recurrent bytes without the missing `state_dtype` /
  `state_shape` implementation.
- Any even 3-way sharding claim for 40 GDP heads, 32 query heads, or 512
  experts without documenting padding/remainder behavior.
- Any 32-bit byte/numel arithmetic for checkpoint tensors or aggregate KV.

## Assumptions, conditional opportunity, counterargument

- Native vLLM path serves Flash with BF16 trunk and packed MXFP4 routed
  experts; SGLang's MXFP8 trunk conversion is a different code path.
- Native text KV default is `fp8_ds_mla` with block size 64; BF16 is the
  full-precision control. 409,600 and 1,048,576 are multiples of 64, so no
  block padding is needed for those exact lengths.
- Opportunity (conditional): with 64-bit accounting and per-rank sharding,
  weights + 8x409,600 FP8 KV appear to fit only if expert/trunk sharding is
  balanced across the actual rank count and GDP state is separately budgeted.
- Counterargument: 3 ranks do not divide 40 GDP heads, 32 query heads, or 512
  experts evenly; native README validates TP=2/4/8 only. Uneven/padded shards
  and replicated tensors can erase the apparent headroom.
- Minimal disproof: one independent computation from headers, one check of
  the target script's claimed numbers, and one arithmetic check for >2^31
  overflow and padding.

## Exactness and validation

- Byte totals use exact integers from header `data_offsets`; binary units are
  `GiB = 2^30`, `MiB = 2^20`, `KiB = 2^10`.
- Logical parameter counts double packed U8 MXFP4 weight elements and exclude
  E8M0 scale bytes; resident bytes include all tensor data, including scales.
- Independent script `work/d78/independent_check.py` recomputes the baseline
  and assertions; it never imports or executes `ml5_account.py`.
- Target script is audited statically and its formulas are compared against
  the baseline; any dynamic check is a fresh script under `work/d78/`.

## Future isolated hardware protocol (not run here)

- On a dev build machine only, measure actual allocator footprints for native
  vLLM TP=2/4/8, FP8 and BF16 KV, then compare with these byte-exact bounds.
- Separate loaded weights, KV pool, GDP state, top-k index buffer, and
  transient activation padding in the measurement.
- Preserve greedy and sampled parity; replay 8 x 409,600 and 1M contexts.
- No compute-node build or deployment in this task.

## Retention and fallback

- Retain `work/d78/INDEPENDENT_BASELINE.md`, `work/d78/independent_check.py`,
  and `work/d78/REPORT.md` as review artifacts.
- Fallback if any supplied source is insufficient: record the precise gap and
  keep identity/parameter formulas conditional; do not invent evidence.
