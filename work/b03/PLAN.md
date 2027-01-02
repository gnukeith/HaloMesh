# B03 PLAN — expert-local reuse across simultaneous routed rows (v8)

[Local workflow details omitted.]
Inputs read: `cycle/brief.md`, `../d55/{report.md,oracle.py}`,
`../reference-v8` (kernels + runtime), `cycle/upstream/{Strata,DeepInfer,FreeToken,ktransformers}`
[Local workflow details omitted.]

## 1. Current full path and cost

Per rank (3 ranks, RDMA). `loader.cpp:609-640` splits the expert **intermediate**
dimension: global 2304 rows of w1/w3 and 2304 columns of w2 are split by
`split32_extents` into 768 per rank. So each rank holds local
w1/w3 = [768,5120], w2 = [5120,768], all 384 routed experts plus the shared
expert. Routing is replicated: the gate is row-sharded and
`allgather_columns(..., ShardSplit::Rows)` (`forward.cpp:1518`) gives every rank
identical logits, hence identical routes. `do_ffn` output is a genuine rank
partial, summed by an RDMA allreduce (`collectives.cpp:472-499`).

Per-rank logical weight bytes (d55 §3, re-derived here):
routed MXFP4 matrix 2,088,960 B, routed bundle 6,266,880 B;
shared FP8 matrix 3,936,000 B, shared bundle 11,808,000 B;
native BF16 shared bundle 23,592,960 B.

Dispatch selector (`forward.cpp:1530,1579-1619`):
- `slice.original >= grouped_min` (65) → grouped, chunked by 4096 rows.
  Routed reads `sum_e ceil(rows_e / expert_rows(m,experts))`
  (`linear.hip:1458-1498`); shared reads `ceil(m/64)`
  (`linear.hip:1900-1901`, `launch_grouped`).
- else chunk by 64 via `ProjectionSlice::tile`; `tile.original > 1` → dedup
  (one read per **distinct** expert per chunk, `build_schedule`,
  `linear.hip:1949-1997`); `tile.original <= 1` → M1 persistent (6 routed + 1
  shared, no cross-row dedup).

## 2. Work to remove

Repeated reads of the *same* expert matrix inside one logical dispatch:
(a) grouped routed tile re-reads under route concentration,
(b) grouped shared-expert 64-row tiling,
(c) dedup 64-row chunk boundary when a step has >64 rows (verify batches up to
    `kSpecBatchRows`=576),
(d) M1 rows that could share an expert with a simultaneous row.

## 3. Transformation (ESRS)

Expert-Stationary Row Streaming: for each expert, stage the weight panel once
and stream **all** row-jobs routed to it through it, instead of re-staging the
panel per row-tile. Bounded by `R_max` rows per block so block skew stays finite.

## 4. Assumptions

- Routes are valid (6 distinct in-range IDs per row); `expert_order` accepts.
- No cache/L2/DRAM modelling; one logical full-matrix read is one read.
- Per-rank matrices are the local 768-wide slices.
- TP split is equal (768/768/768), so per-rank read counts are identical.

## 5. Conditional end-to-end opportunity, and the counterargument

Opportunity is **entirely conditional on route overlap and on row count**.
Counterargument, stated up front so it can be falsified: with 384 experts and
topk 6, 8 simultaneous rows contribute 48 routes and only ~45 distinct experts,
so cross-row dedup is worth ~1.06x at 8 sessions under uniform routing — and
the existing dedup path **already collects it**. If that arithmetic holds, ESRS
is worth ~0 at 1/2/4/8 sessions and its value is confined to prefill (shared
re-reads and skewed routed tiles). I expect the negative result; the oracle
must be able to show it.

## 6. Minimal disproof

Show any of: (i) distinct-expert count at 8 sessions materially below 45 under
uniform routing; (ii) ESRS reducing reads at rows<=64 over the real dedup path;
(iii) the reduction-order check passing on a deliberately wrong order.

## 7. Exactness

Canonical per-row order is fixed by the public ABI (`halomesh_kernels.h:154`,
`:170`, `:178-179`) and implemented identically in `dedup_reduce`
(`linear.hip:2387-2399`), `persistent` (`linear.hip:900-919`) and
`grouped_schedule` (`linear.hip:1489-1492`): each routed slot's W2 result is
rounded to BF16, then accumulated in FP32 in **ascending expert ID** order, then
the shared expert is added **last**. The order depends only on the row's own
route IDs, never on how rows are grouped. So regrouping rows is order-preserving
iff each per-slot contribution is computed by the same arithmetic and the final
per-row sum uses that exact sequence. Gradients are irrelevant: forward only, no
per-row accumulation is shared.

## 8. Independent validation

CPU oracle + deterministic unit tests + a float32 differential that must be
bit-identical for the real transformation and must *differ* for three mutants
(wrong reduction order, shared-first, dropped slot). Traffic ledger built from
the executed plan, not from the plan's claim, so an over-claimed reuse window is
caught.

## 9. Future isolated hardware protocol (not run here)

Dev machine only: build v8 with an ESRS variant behind an explicit opt-in handle,
A/B on a single rank with identical routes, compare greedy tokens bit-for-bit
plus per-layer expert-read counts from a device ledger. No cluster push.

## 10. Retention and fallback

Retain ESRS only if the oracle shows reads fall **and** the differential is
bit-identical **and** block skew stays bounded. Fallback experiment: if ESRS
loses on skew, keep the current tiling and only apply ESRS to the shared expert.
