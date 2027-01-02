# D141 PLAN — independent challenger: persistent dense KV and indexer KV geometry

Assignment: E independent challenger, no formal review, priority critical. Sole writable
destination `work/d141` in this isolated worktree; assigned core 2 lock; one job; no
[Local workflow details omitted.]
Inputs read (read-only): P = cycle/public, M = cycle/e09/kernels/runtime/src/hm_ml5,
compare-v1/me3, common briefs (`brief.md`, `frontier.md`, `review policy`,
`compare-v1/brief.md`, `compare-v1/events.md`).

## 1. Current path and the cost of the gap

`compare-v1/me3` produced a per-rank placement model whose largest terms are the
replicated KV caches. Its cache inputs are partly ungrounded:

- indexer cache shape is left as two alternatives: variant A = 8 heads x 128 = 1024
  elements/position/layer, variant B = one 128-element row. At S=8 its own numbers show
  A vs B moves a rank peak by 38.2 GB;
- byte accounting uses 1 byte per fp8 element (512 B dense row, 128 B indexer row) while
  me3 REPORT §9 records an unresolved a121 claim of 528 B and 132 B per row;
- primary counts use generation headroom 550 and N = 4 pending anchor rows, not the
  current 8192 generation requirement;
- me3 §7 prints "GDP state (8 sessions) = 20,717,760" while its peak code adds
  state x 8 (165,742,080) plus backups (165,742,080): the printed table rows differ from
  its own peak by 145,024,320 B on rank 0.

## 2. Work this increment does

One bounded Python 3 stdlib program (`cache_model.py`, no upstream code executed, no
payload read) that:

1. parses `public/params.json`, the 13 published safetensors headers, the GGUF text
   metadata, and source markers in P and M (line-numbered, asserted);
2. derives independently: active layers, dense KV and indexer KV shape, dtype,
   replication, activation mask and page geometry;
3. tests me3's variant A and variant B against the published indexer weights/headers and
   GGUF metadata; prints a verdict per variant and the exact missing evidence for any
   unproven byte/page detail;
4. corrects counts to S x (409,600 input + 8,192 generation + required speculative
   anchors), writes component tables for S=1/2/4/8 and ranks R=1/2/4/8;
5. runs discriminating negative controls (omitted dense KV, omitted indexer KV, omitted
   MTP allocation, variant-A shape substitution, omitted anchors, floor page rounding,
   omitted scale metadata, checked-u64 overflow probe) plus positive invariants and a
   reproduction cross-check of me3's old cache arithmetic;
6. reconciles corrected cache terms against me3's non-cache terms (clearly labelled as
   not re-derived here) and records the me3 table-vs-peak discrepancy.

## 3. Assumptions and status

| # | assumption | status | source |
|---|---|---|---|
| A1 | trunk DSA layers are pattern `*` / `dsa.sharing=full` / published indexer weights | TO VERIFY | P/params.json, P/flash headers |
| A2 | dense KV = K and V, one head, head_dim 256 = 512 elements/token/layer | TO VERIFY | params, headers, GGUF |
| A3 | indexer KV = one 128-element key row/token/layer; 8 is query heads | TO VERIFY | headers, GGUF, M, model code |
| A4 | one KV head and indexer wk are replicated on every TP rank | TO VERIFY | sglang code, M ownership |
| A5 | KV dtype trunk fp8, MTP dense bf16, MTP indexer fp8 | TO VERIFY | params flags; README conflict |
| A6 | `fp8_ds_mla` per-token byte layout and scale bytes | **UNRESOLVED / MISSING** | README names it only |
| A7 | attention block size 64 tokens | TO VERIFY | README line 213 |
| A8 | packed hybrid block geometry (`packed_hybrid_block_size`) | **MISSING** | body not in P |
| A9 | MTP/GDP state shape and speculative KV row allocation | **PARTIAL** | wrapper calls absent bodies |
| A10 | required speculative anchor rows = 1 anchor + 3 draft tokens = 4 | TO VERIFY | MTP 3-token config + P drafter anchor convention |

## 4. Conditional opportunity and counterargument

Resolving the indexer shape is the largest single placement correction available: if
variant B applies, me3's variant-A peak is built on an 8x overcount of both trunk and MTP
indexer caches (38.93 GB/rank at the corrected T=417,796, S=8). Every rank still holds
the full cache because one KV head and indexer keys are replicated; if the deployed
runtime sequence-shards KV instead, per-rank bytes fall by ~R but nothing in P or M
declares that contract.

Counterargument: the published `fp8_ds_mla` layout may carry per-128-element scale
metadata (528/132 B per row) that the raw element count omits; at S=8, T=417,796 that is
815,537,792 B/rank more than the raw count. Without the `fp8_ds_mla` definition in the
assigned snapshot, neither 512/128 nor 528/132 is proved.

## 5. Minimal disproof

- Variant B is refuted if any published indexer key projection has 8 x 128 output rows,
  or k_norm has 8 x 128 elements, or model code caches 8 key rows per token. Absent.
- Variant A is refuted if the only key projection is 128 rows and 1024 is the query
  projection (`wq_b`), as headers/GGUF/M show.
- Raw 1-byte accounting is confirmed only if `fp8_ds_mla` is defined scale-free in P/M.
  It is not; the missing source is named explicitly.
- Any checker control left uncaught disproves the checker.

## 6. Exactness

Integer arithmetic only, checked for uint64 overflow on every multiply/add; no timing,
tok/s, prefill, TTFT, parity, hardware or device claim. Page counts use integer ceiling.
Synthetic CPU arithmetic only; no upstream code is compiled or executed. Distinguish
source-proved facts, arithmetic consequences, and missing/unresolved items.

## 7. Independent validation

Every derived fact carries a file:line into P, M or me3. Header/GGUF/source counts are
cross-checked against each other; old me3 cache terms are recomputed from the geometry
and asserted equal to me3 `results.txt`. No writes to inputs; run.sh verifies 34 input
digests before running under the exclusive core 2 lock and limits.

## 8. Future isolated hardware protocol

None. L1 math + L2 header reconciliation only; no device step is proposed.

## 9. Retention and fallback

`run.sh` replays deterministically and rewrites `results.txt`, `results.json`,
`manifest.sha256` inside this folder only. If an input pin or header geometry changes,
the reconciliation fails loudly rather than falling back to me3's numbers.
