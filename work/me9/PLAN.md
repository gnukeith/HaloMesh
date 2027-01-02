# ME9 PLAN — executable binding validator, OBLITERATUS GGUF vs native model contract

Assignment: E (portability), modified-checkpoint track. Work only in `work/me9`;
core 11; one job; read-only inputs P (cycle/public, incl. gguf + flash + params.json),
M (cycle/e09/kernels/runtime/src/hm_ml5), cycle/d65, cycle/compare-v1/me1, common briefs.
[Local workflow details omitted.]
payload read or acquired, no weight conversion, no commits, no writes outside work/me9.

## 1. Decision this increment settles

Can the first attention projections and the first routing projections of the
OBLITERATUS NemoChonk-Flash GGUF variant bind to the **required native model
contract** (the Mistral-5-Flash / ML5 expected table that the supplied loader
enforces), and if not, what exactly is missing?

me1 inventoried containers and counts. It stopped at "no supplied runtime binds GGUF
tensor names". This increment goes past the inventory: it produces a per-tensor
binding verdict with named reasons, a derived block-index mapping that is checked
against all 52 blocks, and executable controls that prove each refusal discriminates.

## 2. Current full path and cost (bytes and decisions only, never speed)

| stage | what exists | what stops it |
|---|---|---|
| native contract | params.json + `build_expected` rules + 13 published header captures (77,432 entries) | nothing; fully declared |
| GGUF declarations | 7 header-only captures, 1,348 + 277 tensors, 64 metadata kvs on shard 0 | payload absent (file size == data offset) |
| GGUF -> native name map | **nothing in any supplied input** | no source declares a single GGUF tensor name except d65's routed-slab self-contract |
| identity | **nothing** | no digest list, no payload |
| consumer | ML5 loader refuses GGUF magic outright (`hm_ml5_loader.cpp:688-690`) | no GGUF binding path exists |

Cost unit for this lane: decisions and bytes. Binding the two target groups needs
30 non-expert native tensors plus 2,048 expert tensors; the payload that would ever
have to be checked for the two groups is dominated by the routed slabs.

## 3. Work this increment does

1. `ggufdecl.py` — fail-closed GGUF v3 declaration parser (header only; bounded
   payload read only when a caller asks and only inside the physical file).
2. `contracts.py` — native contract derived from params.json + the loader's own
   group rules, cross-checked against the published safetensors header captures;
   plus the OBLITERATUS self-contract rules re-implemented from d65 with file:line.
3. `validator.py` — candidate GGUF->native map (declared as DERIVED, not supplied),
   per-tensor binding verdicts, group verdicts, and the structural checks:
   block layout, orientation/permutation, missing tensors, dtype, container,
   tokenizer evidence, position evidence, proposer exclusion, payload availability,
   optional identity oracle.
4. `synth.py` — tiny synthetic GGUF v3 files with real payload bytes at a tiny
   native geometry produced by the same rule engine.
5. `bindcheck.py` — real run + synthetic control matrix -> `report.json`.

## 4. Assumptions and their status

| # | assumption | status |
|---|---|---|
| A1 | `build_expected` group rule: leader char M/* , optional following E, '-' standalone | READ `hm_ml5_loader.cpp:321-345` |
| A2 | GGUF block b corresponds to native mixer group b | TO VERIFY over all 52 blocks |
| A3 | a native dense group attaches to the preceding mixer block | TO VERIFY (4 sites) |
| A4 | GGUF dims are fastest-axis-first, i.e. reverse of the native safetensors shape | TO VERIFY against every bindable pair |
| A5 | GGUF MXFP4 block axis is ne[0], 32 elements / 17 bytes | READ `obl_gguf_manifest.hpp:123-124`, verify by byte arithmetic |
| A6 | no supplied source maps any GGUF tensor name to a native name | TO VERIFY by grep over M, P, d65 |
| A7 | the variant is a declared finetune of the published base model | TO VERIFY from shard-0 metadata |

## 5. Minimal disproof

- A2/A3/A4 die if any of the 52 blocks disagrees in mixer kind, MoE flag, dense
  attachment, or tensor orientation.
- The dtype and container refusals die if a supplied declaration shows the native
  tensor in that dtype/container; the published native headers are the arbiter.
- The "no declared map" claim dies if any supplied file contains a GGUF tensor name
  bound to a native name.

## 6. Negative controls (each must be refused, and the positive control must bind)

shape-preserving wrong identity (same shapes, swapped payload identity);
shape-preserving wrong scale; unsupported ggml type; partial shards (missing shard,
short payload, missing split metadata); permuted dims with identical byte size;
MXFP4 block-axis permutation; missing required tensor; wrong vocab / wrong context;
injected proposer identifiers (`blk.52`, `nextn`, `mtp`); wrong block layout.

## 7. Exactness

Counts, names, dims, dtypes, byte arithmetic and declared metadata only. No timing,
no tok/s, no TTFT, no concurrency, no GPU, no RDMA, no inference parity, no claim
about any weight value. No real payload byte is read; synthetic payload bytes are
deterministic non-weight patterns created by this study.

## 8. Independent validation

Every rule carries a file:line citation. The native contract is validated against
the published header captures, not only against my reading of the loader. The
derived block mapping is validated against all 52 blocks and against tensor-level
evidence, not only metadata arrays. Each control is run in the same code path as
the real verdict.

## 9. Future isolated hardware protocol

None. This lane needs no hardware; payload stays unavailable and no device step is
proposed.

## 10. Retention and fallback

`run.sh` reruns everything under the assigned core, lock and limits and rewrites
`report.json`; `SHA256SUMS` covers every artifact. If a future loader revision
changes the expected table or a publisher supplies a real binding manifest, the
validator fails loudly instead of degrading into a partial pass.

## 11. Blockers

Payload and identity sources are absent for every track; the variant declares a
finetune. Both are reported fail-closed, never as a silent pass.

## 12. Resolution (outcomes live in REPORT.md)

A2, A3, A4, A5, A6 and A7 are resolved by the run, not by assertion: the block-index map is checked
on all 52 blocks (`block_layout` PASS), orientation is decided per bindable pair, the MXFP4 block
arithmetic reproduces d65's pinned payload byte totals exactly, no supplied file declares a
GGUF->native name map (`declared_map_absent` PASS), and the declared finetune provenance is
recorded separately as a policy gate. Payload and identity remain absent and are reported
UNAVAILABLE, never as a pass.
