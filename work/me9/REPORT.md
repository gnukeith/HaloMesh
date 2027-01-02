# ME9 REPORT — executable binding validator: OBLITERATUS GGUF vs the required native model contract

Assignment: E (portability), modified-checkpoint track. Work dir `work/me9` only; core 11; one job.
[Local workflow details omitted.]
no weight conversion, no commits, no writes outside `work/me9`.

## 1. Verdict

Both target groups are **REFUSED** — not "unproven", refused, for reasons that live in the
declarations themselves.

| target | GGUF block | native group | slots | tensors | verdict | compatible (unproven) | refused |
|---|---|---|---|---|---|---|---|
| first attention | `blk.0` (GDP mixer, dense group attached) | `layers.0.` + `layers.1.` | 23 | 23 | REFUSED | 9 slots / 884,178,944 B | 14 slots |
| first routing | `blk.3` (MQA mixer + MoE) | `layers.5.` | 32 | 2,076 | REFUSED | 11 slots / 399,378,432 B | 19 slots / 2,065 tensors |

Refusal classes (slot counts; tensor counts in brackets where a slot is an expert family):

**first attention, `blk.0` → `layers.0.` + `layers.1.`**
- 9 `REFUSED_DTYPE` — declared F32 where the native slot is BF16 (`attention_norm`, both
  `attention_connection` read/write logits, `layers.1` `ffn_norm` and `ffn_connection` read/write
  logits, `o_norm`, `decay.A_log`, `decay.dt_bias`).
- 3 `REFUSED_FUSED` — one declared `blk.0.ssm_conv1d.weight` `[4, 28160]` F32 would have to fill
  `q_conv1d`, `k_conv1d` and `v_conv1d`. Declared elements 112,640 equal the required 112,640, so the
  only difference is a split — which is a conversion.
- 2 `REFUSED_NO_CANDIDATE` — the two `writer.discount.retention_logit` slots `[3]` BF16 have no
  declared tensor (see §4).

**first routing, `blk.3` → `layers.5.`**
- 15 `REFUSED_DTYPE` — including the routing projection itself: declared
  `blk.3.ffn_gate_inp.weight` `[5632, 512]` F32 (11,534,336 B) against native
  `layers.5.gate.weight` `[512, 5632]` BF16 (5,767,168 B).
- 2 `REFUSED_CONTAINER` [2,048 tensors] — `blk.3.ffn_up_exps.weight` / `ffn_down_exps.weight`
  (MXFP4, `[1536, 7168, 512]` / `[7168, 1536, 512]`) store blocks inline while the native contract
  wants separate weight and scale tensors. Per-expert declared bytes 5,849,088 equal the native pair
  bytes 5,849,088, so the difference is a pure byte de-interleave — a conversion either way. Covered
  2,994,733,056 B per family.
- 2 `REFUSED_NO_CANDIDATE` — retention-logit slots again.

The routing bias is the one routing tensor that is dtype-compatible: declared
`blk.3.exp_probs_b.bias` `[512]` F32 against native `layers.5.router_biases` `[512]` F32 (2,048 B),
recorded as `COMPATIBLE_UNPROVEN`.

20 slots in total are `COMPATIBLE_UNPROVEN`: shape, dtype and byte size agree with the native slot,
but identity cannot be proven — payload reads are disabled for the real inputs and no digest list
exists in any supplied input. **UNPROVEN is not PASS.**

Declared but unmapped under the derived map: `hc_attn_mix.weight`, `hc_ffn_mix.weight` (§4).

## 2. Reproduce

```
bash work/me9/run.sh
```

which is exactly

```
cd <repo root> && export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 TMPDIR=$PWD/work/me9 \
  && ulimit -c 0 -f 16384 \
  && flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 \
     taskset -c 11 python3 work/me9/bindcheck.py --out work/me9/report.json
```

It writes only inside `work/me9` (`report.json` and `synth/*.gguf`) and exits non-zero if any
negative control fails. Output is deterministic: two runs with different `PYTHONHASHSEED` (0 and
12345) produced byte-identical `report.json` and byte-identical synthetic fixtures.

## 3. Structural checks on the real inputs

| check | status | what it establishes |
|---|---|---|
| `native_contract_derivation` | PASS | 75,080 derived trunk tensors vs 75,080 published; 0 missing, 0 extra, 0 dtype/shape mismatches |
| `block_layout` | PASS | 52 native mixer groups vs 52 declared blocks; mixer kind, MoE flag, dense attachment, kv-head and expert-ffn metadata agree on all 52 |
| `routed_slab_axis` | PASS | 72 routed slabs declared in the native in/out axis order (a permutation keeps the byte size, so this is decided on dims, not bytes) |
| `tokenizer_evidence` | PASS | vocab 262,144 declared = native; tokens array 262,144; embedding tensors agree in dims |
| `position_evidence` | PASS | context 1,048,576; rope base 10,000; rms epsilon equal as float32 |
| `proposer_exclusion` | PASS | 0 forbidden identifiers (`mtp`, `nextn`, `blk.52`, …) across 1,348 tensor names and all metadata keys; `block_count` 52 |
| `shard_completeness` | PASS | 6 shards, `split.count` 6, `split.tensors.count` 1,348, 1,348 parsed |
| `obl_self_contract` | PASS | d65 pins reproduced from declarations: 1,348 tensors (506 BF16 / 770 F32 / 72 MXFP4), 72 slabs pinned by shard and offset, declared payload 248,561,258,828 B |
| `obl_mmproj` | PASS | projector shard: 277 tensors (212 BF16 / 65 F32), architecture `clip`, data offset 18,432, declared payload 3,430,520,832 B |
| `declared_map_absent` | PASS | 56 supplied files scanned; 0 bind a GGUF tensor name to a native name; 4 mention GGUF names only |
| `payload_availability` | **UNAVAILABLE** | every shard is header-only (file size == data offset): 0 of 248,561,258,828 declared payload bytes present |

**UNAVAILABLE is not a pass.** The byte pins were also checked for discrimination: dropping one
declared tensor from the real sets in memory flips both self-contract checks from PASS to FAIL with
explicit byte mismatches, so those PASSes are not vacuous.

## 4. The finding that decides this variant

The residual-connection parameterization does not match the required native contract, and the
mismatch is visible in the declarations alone:

- the variant declares **221** tensors of shape `[3]`, all F32;
- the native contract requires **313** slots of shape `[3]`: 221 read/write logits plus **92**
  `writer.discount.retention_logit` slots. So 92 native slots have no declared tensor of that shape
  at all — independent of any name map;
- the variant instead declares **92** tensors of shape `[3,3]` (`hc_attn_mix` ×52, `hc_ffn_mix` ×40),
  and the published native declarations contain **0** nine-element tensors anywhere in 77,432
  entries, so those 92 tensors have no native slot at all.

The counts coincide (92 unfilled native slots, 92 extra declared tensors); the shapes do not (3 vs 9
elements). Bridging them would be a reshape plus a precision change, i.e. a conversion. The dtype is
wrong on both sides of the gap: every `hc_*` tensor is F32 while every native residual slot is BF16.

Under the derived map, `hc_attn_read`/`hc_attn_write` → `attention_connection` read/write logits,
`hc_ffn_read`/`hc_ffn_write` → `ffn_connection` read/write logits, `hc_moe_read` →
`shortcut_moe_reader.read_logit`; `hc_attn_mix` and `hc_ffn_mix` are left explicitly unmapped.

## 5. Negative controls (18 of 18 behaved as expected)

Positive controls first, so a bindable artifact is proven reachable in this engine:
`baseline_manifest_block0_oracle` → **BOUND**; the same fixture without an identity oracle →
**UNPROVEN**.

| control | expected | result |
|---|---|---|
| wrong identity (same shapes, swapped payload) | REFUSED / `REFUSED_IDENTITY` | as expected |
| wrong scale (shape-preserving, payload ×2) | REFUSED / `REFUSED_IDENTITY` | as expected |
| permuted dims (identical byte size) | REFUSED / `REFUSED_ORIENTATION` | as expected |
| unsupported ggml type (I8) | REFUSED / `REFUSED_UNSUPPORTED_TYPE` | as expected |
| missing required tensor | REFUSED / `REFUSED_MISSING` | as expected |
| dtype mismatch (BF16 slot, F32 declared) | REFUSED / `REFUSED_DTYPE` | as expected |
| injected proposer (`blk.52`, `nextn`) | `proposer_exclusion` FAIL | as expected |
| wrong vocab | `tokenizer_evidence` FAIL | as expected |
| wrong context | `position_evidence` FAIL | as expected |
| wrong block layout (indexer on a GDP mixer) | `block_layout` FAIL | as expected |
| partial shards (`split.count` 2, one shard) | `shard_completeness` FAIL | as expected |
| truncated payload | UNPROVEN + `payload_availability` FAIL | as expected |
| routed slab axis permutation | `REFUSED_CONTAINER` + `routed_slab_axis` FAIL | as expected |
| variant-style block 0 | REFUSED (dtype / fused / no-candidate) | as expected |
| variant-style block 1 routing | REFUSED (dtype / container / no-candidate) | as expected |
| manifest-style block 1 routing | REFUSED (container) | as expected |

Honest note: five of these (proposer, vocab, context, block layout, partial shards) are
**check-level** controls. They prove the surrounding check fires; the tensor binding itself is
unaffected by them, and the report says so instead of claiming a group refusal.

## 6. Smallest real missing step for E

Nothing E can obtain will make these two groups bind:

1. **Not fixable by any artifact short of a different container.** 24 slots are dtype refusals
   (F32 declared, BF16 required), 3 are a fused conv1d that would have to be split, 2 slots /
   2,048 tensors are an MXFP4 container that would have to be de-interleaved, and 4 slots have no
   declared tensor at all. Each needs a precision change, a split, or a byte de-interleave — i.e. a
   conversion, which the native published-weights rule forbids for the primary model.
2. **Payload and digests do not help.** The 20 compatible slots (1,283,557,376 B) would move from
   UNPROVEN to BOUND with published per-tensor digests plus payload bytes inside the files, but the
   group verdict stays REFUSED while (1) stands. Payload is header-only today, and no digest list
   exists in any supplied input.

So the smallest real missing step is **one declaration artifact: the publisher's own GGUF→native
binding manifest for this variant** — name, role, axis order and container semantics per tensor. It
is genuinely missing (0 of 56 supplied files bind a GGUF name to a native name) and it is the only
missing input that needs no payload. What it would settle:

- whether the 92 `[3,3]` mix tensors are intended to replace the 92 native `retention_logit` slots,
  or are extra state the native runtime cannot consume;
- whether the F32 declarations are intentional (they are the largest single refusal class);
- whether `blk.N.ssm_conv1d.weight` is a fused q/k/v conv, and whether the MXFP4 slabs are intended
  as weight+scale pairs.

What it cannot do: make these two groups bind. The only routes to a bindable artifact are a
native-container publication of this variant, or an explicitly approved conversion — the latter is
contract-breaking and quarantined, not a portability step.

Whole-model scope, recorded for completeness: the native contract declares 2,068 `mtp_layers.*`
tensors and the variant declares none (d65 forbids proposer identifiers), so even a fully bound
trunk would not satisfy the entire native contract. The two target groups do not include that block.

## 7. Provenance (kept separate from the structural verdict)

Declared in shard-0 metadata, recorded as a policy gate and never mixed into the geometry result:

- `general.name` = `NemoChonk Flash 422B OBLITERATED V8 ONPOLICY200`
- `general.finetune` = `OBLITERATED-ONPOLICY200`
- `general.base_model.0.name` = `NemoChonk Flash 422B A24B Preview`, organization `Mistralai`, a
  public repo URL is declared
- `general.license.name` = `mistral-5-ecosystem-open-weight-license`

Under the native published-weights rule this is an owner policy decision, not a binding result.
This study does not decide it.

## 8. Evidence discipline and limits

- Every rule carries a `file:line` citation into the supplied sources; per-verdict citations are in
  `report.json`.
- The native contract is derived from `params.json` plus the loader's group rules, then **validated
  against the published safetensors header captures** (0 missing, 0 extra, 0 dtype/shape mismatches)
  — not only against my reading of the loader source.
- The GGUF→native name map is explicitly **DERIVED**. No supplied file declares one;
  `declared_map_absent` scans 56 files and finds none.
- The block-index map (GGUF `blk.b` ↔ native mixer group `b`, dense groups attaching to the preceding
  mixer) is derived and checked on all 52 blocks.
- Real inputs were parsed as declarations only; payload reads are disabled for them. The only payload
  bytes ever read back are the synthetic fixtures' deterministic non-weight patterns.
[Local workflow details omitted.]
  no writes outside `work/me9`.
- This lane reports bytes and decisions only: no timing, throughput, latency, GPU, RDMA or parity
  claims.
- UNAVAILABLE is never reported as PASS.

## 9. Files

- `/workspace/HaloMesh/work/me9/PLAN.md`
- `/workspace/HaloMesh/work/me9/REPORT.md`
- `/workspace/HaloMesh/work/me9/run.sh`
- `/workspace/HaloMesh/work/me9/bindcheck.py`
- `/workspace/HaloMesh/work/me9/validator.py`
- `/workspace/HaloMesh/work/me9/checks.py`
- `/workspace/HaloMesh/work/me9/contracts.py`
- `/workspace/HaloMesh/work/me9/ggufdecl.py`
- `/workspace/HaloMesh/work/me9/synth.py`
- `/workspace/HaloMesh/work/me9/report.json`
- `/workspace/HaloMesh/work/me9/synth/` (18 fixtures)
- `/workspace/HaloMesh/work/me9/SHA256SUMS`