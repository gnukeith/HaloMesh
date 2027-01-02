# E09 REPORT — first executable loader increment, three-rank Mistral 5 Flash

## Result

A host-only C++ loader now turns the published Mistral 5 Flash safetensors
headers into checked byte ranges, rank-local native byte spans and one
operation binding per tensor. It binds **all 77432 published tensors across all
92 pattern positions, 52 mixers, 512 experts per MoE layer and every head
group**, with **0 unbound and 0 unsupported**. It is an add-only patch: five new
files, zero edits to existing engine sources.

No speed is claimed. This increment produces no tok/s, TTFT, prefill or
latency number, and none may be inferred from it.

## What runs

```
tools/run_e09.sh [public-dir]          # fixtures + published headers
tools/mutation_control.sh              # four discriminating controls
```

Both run one job on `taskset -c 5` under `ulimit -f 16384` and
`ulimit -v 921600` (900 MiB).

## Published-header census (headers only, no payload read)

| quantity | value |
|---|---|
| shards | 13 |
| pattern groups | 56 |
| expected tensors | 77432 |
| published tensors | 77432 |
| published bytes | 258257436246 |
| bound / unused / unsupported | 77156 / 276 / 0 |
| byte-range aliases | 0 |
| header bytes read | 8594624 |
| payload bytes present | 0 |
| descriptor memory | 27360848 (26.1 MiB) |
| spans | 79916 |

`published bytes` equals `consolidated.safetensors.index.json`
`metadata.total_size` exactly, independently of the index.

Byte accounting closes exactly:
`split 254554052864 + replicated 309101910 + unused 3394281472 = 258257436246`.

Per rank, 3 ranks, declared tensor-parallel ownership:

| rank | resident bytes | spans | contiguous read runs |
|---|---|---|---|
| 0 | 85588081174 | 26688 | 612797 |
| 1 | 85209986422 | 26688 | 612797 |
| 2 | 84683290998 | 26540 | 612649 |

Unused components are declared, not dropped: the vision tower is 276 tensors /
3394281472 bytes, bound as `OWN_UNUSED` with `BS_UNUSED`. Requesting it
returns `ST_ERR_VISION_UNSUPPORTED`; it is never silently enabled.

## Nondivisible shards, actually exercised

Splits are unit-based, so a column split mirrors its row-split partner by
construction. On the published headers:

- 512 experts over 3 ranks gives 171/171/170 per layer (span-count delta
  148 = 4 tensors x 37 layers).
- MQA `wq` is 32 heads x 256; rank 1 owns 11 heads
  (`layers.56.attention.wo.weight`, 5632 run bytes, stride 16384).
- GDP `wo` is 40 heads x 64; rank 2 owns 13 heads
  (`layers.58.attention.wo.weight`, 1664 run bytes, stride 5120).
- `shared_experts.w2` splits 7168 columns 2390/2389/2389.
- A split with fewer units than ranks returns `ST_ERR_SHARD_EMPTY`; it never
  emits an empty span.

## Data flow proven on synthetic fixtures

Same loader, real safetensors containers with real payload, real `pread`:

| operation | shape | result |
|---|---|---|
| A: BF16 row-split matvec, concatenated | 16x12, rows/rank 8/4/4 | bit-exact vs an independent whole-tensor read |
| B: BF16 column-split matvec, all-reduced | 12x16, cols/rank 8/4/4, 12 runs each | bit-exact vs an independent whole-tensor read |
| C: RMSNorm with a replicated gain | 12 elements | identical bytes on 3 ranks, bit-exact |
| D: MXFP4 scale bytes | 16 scale spans | bytes equal the published range; 1 E8M0 byte per 32 elements; experts/rank 2/1/1 |

Fixture payloads are small integers, so every partial sum is exactly
representable in FP32 and any association order must agree bit for bit. That is
what makes the comparison a real check rather than a tolerance.

Shard B of the fixture publishes its header keys in reverse order, so the
loader must not depend on JSON key order.

## Failure behaviour

630 checks, 0 failures. Every rejection publishes nothing: after any parse
failure `published_tensors == 0` and no tensor stays marked seen.

`ERR_SHORT_READ`, `ERR_NOT_SAFETENSORS` (GGUF magic refused outright),
`ERR_HEADER_LEN` (zero, implausible, or larger than the file), `ERR_JSON`
(unterminated string, trailing bytes, duplicate key, non-object root, extra
tensor field), `ERR_DTYPE` (unknown and expectation mismatch), `ERR_SHAPE`,
`ERR_RANGE` (end before start, range != shape bytes, range past payload),
`ERR_OVERLAP`, `ERR_ALIGN`, `ERR_DUP_NAME`, `ERR_EXTRA`, `ERR_MISSING`,
`ERR_ALIAS`, `ERR_SHARD_EMPTY`, `ERR_UNSUPPORTED` (rank above 4, scale-axis
split), `ERR_VISION_UNSUPPORTED`, `ERR_STATE` (fetch on a header-only shard),
`ERR_IO` (read entirely past a truncated file).

## Discriminating controls

`tools/mutation_control.sh` applies four mutations to a throwaway copy. All
four were detected; none survived.

| mutation | detected by |
|---|---|
| `fetch` reads one byte late | 22 failures, including operations A-D |
| row-split span starts one row late | span-coverage invariant |
| column-split stride off by two bytes | strided-span invariant |
| identical ranges not recorded as aliases | alias census and aliased-span count |

## Assumptions, each checked by code

- A1 `layers.N` indexes the 92-position pattern and only group leaders are
  materialised. Checked: 56 leaders == 56 published prefixes, symmetric
  difference empty.
- A2 `'*'` = DSA/MQA mixer (12), `'M'` = GDP mixer (40), `'-'` = standalone
  dense FFN (4), `'E'` publishes nothing (36). Checked by A1 plus per-prefix
  census.
- A3 `dsa.sharing == "full"` exactly at the `'*'` positions. Checked in
  `verify_completeness`.
- A4 MXFP4 transport is `uint8 (E,N,K/2)` with linear `uint8` E8M0
  `(E,N,K/32)`, block 32 along the unpacked last axis, `w1` only.
  Source: `cycle/public/official-mxfp4_routed_experts.txt`.
- A5 Dense FFN is non-gated `w1` column-parallel + `w2` row-parallel.
  Source: `cycle/public/official-mlp.txt`.
- A6 Absolute offsets are element aligned. Checked on all 77432 tensors, zero
  violations.
- A7 The MTP block publishes no wide-residual glue and no shortcut-MoE reader.
  Declared, not inferred; a checkpoint that publishes them fails completeness.

## Cost of failure

A wrong stride or a silently repacked tensor is a correctness bug no benchmark
catches. The 221610250944 bytes of MXFP4 expert payload (85.9 % of the
checkpoint) are exactly the bytes a loader is most likely to get wrong, which
is why every span is checked against an independent tiling invariant and why
the scale axis is guarded against splitting.

## Memory and I/O work

Header parse reads 8594624 bytes and holds one shard's JSON at a time. The full
descriptor set for 77432 tensors and 79916 spans is 27360848 bytes.

Column splits are strided: 393 of 79916 spans, up to 5632 runs each, giving
about 612797 contiguous runs per rank. Under `pread` that is about 612797
syscalls per rank at load time; under `mmap` plus pointer arithmetic it is
zero extra work. Which one the runtime uses is a measured decision for the next
increment, not an assumption made here.

## Limitations and explicit unsupported states

- Vision binding is unimplemented and refuses to enable.
- No payload exists in this cycle, so no span has been fetched from a published
  shard; `fetch` is proven only on synthetic fixtures.
- The declared ownership table is tensor-parallel. It is a fixed rule table,
  not a placement search, and no pipeline alternative is implemented.
- Scale bytes stay in published linear E8M0 layout. No CuTe/MMA swizzle is
  applied, and none is claimed to be consumable.
- `strtod` is used for non-integer JSON numbers; the loader never calls
  `setlocale`.
- The patch adds files only. It does not touch `runtime/CMakeLists.txt`, so
  the two new tests are built explicitly rather than through `ctest`. Wiring
  them in is a two-line change that was deliberately not made, to keep the
  patch add-only and the engine untouched.

## Next smallest implementation

Wire `fetch` to an `mmap` of the real shards, register the region once, and
run operation A on one published `gdp_wq` slice against a CPU FP32 reference.
That is the first step that can produce a real number.

## Reproduction

```
cd work/e09 && bash tools/run_e09.sh /tmp/hm-delivery-study.CoKUaGGX/review/cycle/public
cd work/e09 && bash tools/mutation_control.sh
```

Input checksums (sha256):

```
3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65  params.json
54cc5c5388dfa8d5158bfc20f8a57fdb749169324e895fe85351d5fa1107130f  consolidated.safetensors.index.json
3e12fc3b56fb25d6cbe3afb42321a3c026380caec344460a145f58d15844f564  sha256 of the 13 concatenated flash header digests
```

## Artifacts

- `kernels/runtime/src/hm_ml5/hm_ml5_json.h` — strict JSON reader
- `kernels/runtime/src/hm_ml5/hm_ml5_loader.h` — descriptors and API
- `kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp` — parse, bind, verify, shard, fetch
- `kernels/runtime/tests/test_ml5_loader.cpp` — fixtures, numeric ops, negatives
- `kernels/runtime/tests/probe_ml5_headers.cpp` — published-header census
- `tools/run_e09.sh`, `tools/mutation_control.sh`
- `patch/e09_loader.patch` — add-only, 5 files, verified to apply to
  `reference-v8/kernels` and to build and pass there
