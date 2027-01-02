# E06 plan of record — three-rank placement solver

Lane E06 (portability). Worktree `experiment/e06-three-rank-placement-solver`, all
files under `work/e06/`. CPU only, `taskset -c 2`, no devices, no payloads,
no target, no approvals.

## 1. Current full path and cost

The problem is a placement problem, not a kernel problem. The full path is:

    checkpoint header census -> block structure -> per-tensor sharding class
      -> legal owner assignment per rank -> per-token state row ownership
      -> activation scratch ownership -> peak vs static memory
      -> per-step bytes, per-link bytes, serial message count

Cost of the path as it exists today (measured here, not assumed):

* 77,432 tensors, 258,257,436,246 B (240.521 GiB) — 85.81 % of it is the
  512 routed experts of 37 MoE blocks (36 trunk + 1 MTP).
* The checkpoint's 92 `layers.N` entries are **sublayers**, not blocks. They
  fold into **52 blocks**; every block has exactly one mixer (40 GDP, 12 sparse
  MQA with its own indexer) and 40 of them also carry an FFN (36 MoE, 4 dense).
  A naive reading of `n_layers = 92` mis-sizes everything.
* Native TP=3 is invalid: dim 5632, vocab 262144, hidden 22528, 32 attention
  heads, 40 GDP heads, 512 experts — none divisible by 3. Only
  `expert_latent_dim` 1536 is.

## 2. Work to remove

* Remove the "one number per layer" habit: the state cost is per **row kind**
  (attention KV row, indexer row, GDP conv row, GDP recurrent row) and per
  block, and each has a different owner rule.
* Remove the 512 B / 128 B row assumption: it omits the block scales. The
  audit in section 2 of the driver quantifies the error.
* Remove replication wherever it is not forced. The single KV head
  (`num_kv_heads = 1`) is replicated under head-TP, and the indexer K row is
  one 128-dim vector shared by all 8 indexer heads, so head-TP replicates the
  indexer scan three times. That is the single largest placement tax.

## 3. Assumptions (all parameterised, none silent)

* Row model: explicit `RowModel` with named candidates and citations.
  Default `fp8_f32scale128` (528 B attention row, 132 B indexer row).
* Alignment: 256 B shard buffers; expert shards 128-aligned on rows and on
  logical K (CuTe MXFP4 scale storage).
* Activation scratch: one prefill chunk of 8192 tokens; the sparse-MQA gather
  workspace is a separate knob because its real size is not in the excerpts.
* Expert reads per step: closed-form expected distinct count, no sampling.
* Link bandwidth and latency are **not** assumed. Costs are bytes and message
  counts only.

## 4. Conditional end-to-end opportunity

If a legal three-rank placement reaches the placement-independent floor, then
per-step bytes per rank are minimal for *any* placement, and the remaining
decode gap is algorithmic, not topological. The floor is
`(non-replicated step bytes) / 3`; nothing can beat it.

## 5. Counterargument

The floor argument assumes the pipeline can overlap three stages. If the
engine cannot keep three micro-batches in flight, pipeline throughput drops to
`1/sum(stage)` instead of `1/max(stage)` and EP-with-pipelined-trunk
becomes competitive. The solver therefore reports **both** the max-rank and
the sum-of-ranks columns.

## 6. Minimal disproof

The claim "a legal three-rank placement exists that is within a few percent of
the floor" is disproved by any of:

1. a legal placement whose peak exceeds 128 GiB on any rank at 8x409600;
2. a byte with no owner, or with two owners inside one rank;
3. a shard that breaks the CuTe 128-row rule or splits a head;
4. a max-rank step byte count below the floor (which would mean the cost model
   double-counts or the floor is wrong).

All four are asserted in `test_e06.py`.

## 7. Exactness

Integer byte accounting throughout; no floating point in any ownership or
memory figure. The only real-valued quantity is the expected distinct expert
count, which is a closed-form expectation, labelled as such, and never enters
a legality decision.

## 8. Independent validation

`e06_verify.py` shares no placement logic with `e06_layouts.py`. It
re-derives every rule from the headers and `params.json`, and it is exercised
by seven targeted mutations of a legal placement (missing owner, duplicated
slice, mid-head slot split, split MTP slots, split expert, split stream set,
over-budget rank). Each mutation must be caught by a named rule.

## 9. Future isolated hardware protocol (not run here)

On three nodes, with the winning cut: load the checkpoint with a placement
manifest, allocate per-rank state for 8 x 409600, run a 409600-token cold
prefill on one session and an 8-session decode, and record per-rank peak
residency, per-link bytes, and step time. Compare against the byte model.

## 10. Retention and fallback experiment

Retain: `e06_inventory.py`, `e06_solver.py`, `e06_layouts.py`,
`e06_verify.py`, `e06_run.py`, `test_e06.py`, this file, `REPORT.md`.
Fallback: if the real ML5 KV row turns out to use UE8M0 scales (516 B) or a
bf16 V row, only `ROW_MODELS` changes; the solver, the verifier and the
conclusion are unaffected.
