# E06 independent review plan (work/d91)

## Scope and constraints
- Independent read-only review of the E06 Mistral 5 Flash three-rank `8 x 409600` layout model.
- Allowed inputs only: `cycle/public/{consolidated.safetensors.index.json,params.json,*.txt}`, `cycle/e06/`, sibling `reference-v8/kernels/`.
- No weight reads, no execution of target code, no external access, no deployment, no global edits, no commits, no approval.
- CPU-only bounded checks on one core (`taskset -c 2`), one process, 512 MiB RAM, `ulimit -f 32768`, loops hard-capped.
- All artifacts under `work/d91/`. Review findings must preserve dissent and separate physical feasibility, current runtime support, and hypothetical bandwidth/cycle projections.

## Blind first step (before opening `cycle/e06`)
Derive an independent inventory and cost baseline from the supplied primary sources:
1. Parse `params.json` and `consolidated.safetensors.index.json`; count tensors, bytes, dtypes, shard assignments, MTP and vision payloads, per-layer classes, expert tensors, scales, and alignment.
2. Read the public architecture/quantization/runtime text extracts and the sibling v8 kernel headers to establish the native weight layout, shard/plan conventions, recurrent/KV/prefix/snapshot obligations, and host/device workspace constraints.
3. State a first-principles rank-memory budget and traffic floor for three ranks carrying native Flash weights, three residual streams, MTP depth 3, eight 409,600-token sessions, and worst-case routing/state/prefix requirements.

## Review path after blind derivation
- Snapshot and read `cycle/e06/` only after the independent inventory is recorded.
- Recompute its inventory, placement, routing/traffic, memory, and lower-bound claims from actual per-stage dependencies.
- Try to refute:
  - rank placement and replicated MTP / shared-expert / router / output-head requirements;
  - alignment, scale, expert packing, and 512-byte or transport granularity;
  - recurrent GDP state, DSA sparse KV/indexer state, and 409,600-token session state for eight independent sessions;
  - host workspaces, graph/capture buffers, prefix cache, and snapshot/restore storage;
  - worst-case expert routing (hot-expert concentration and all ranks hitting the same rank);
  - scheduler/session progress (8 slowest streams, rolling 10 s floor, queueing, MTP draft/verify bubbles, pipeline and collective bubbles).
- Distinguish `[Physical feasibility]`, `[Current runtime support]`, and `[Hypothetical bandwidth/cycle projection]` in every claim.
- Build CPU-only executable counterchecks for the strongest discrepancies, with at least one control that should pass, then run the E06 tests under the stated limits.
- Attempt to reproduce/enable E06 checks only from a private copy if needed; never edit shared inputs.

## Current path/cost to replace or verify
- E06's proposed 3-rank layout and its claimed memory, traffic, and lower bound are the target. Public source facts to confirm first: 92 base layers, 512 routed experts (10 active + 1 shared), native BF16 trunk + MXFP4 routed experts, MTP depth 3, 3 wide residual streams, hybrid GDP/DSA pattern, 409,600-token working sets. No weight bytes are read, so byte counts come only from index metadata and published tensor shapes/dtypes.

## Assumptions and counterargument
- Assumption: the three target ranks are unified-memory gfx1151 nodes linked by RDMA and each must hold its own persistent weights, state, workspaces, and runtime overhead within the same budget.
- Counterargument to test: if weights alone exceed or nearly exhaust per-rank memory after scales/alignment/MTP replication, or if per-session recurrent/sparse state and worst-case routed traffic dominate the stated bound, the layout is physically infeasible or its lower bound is not attainable under the 8-stream workload regardless of kernel speed.
- Minimal disproof: one metadata-derived rank-memory or traffic/state lower bound that exceeds the stated cap by a reproducible amount, or a counterexample showing E06 omitted a mandatory replicated or per-session term. Keep all throughput/cycle numbers explicitly hypothetical.

## Exactness and independent validation
- Use integer byte arithmetic from index metadata and params; validate against public parameter counts and architecture texts.
- Keep checks deterministic and offline; include negative controls (an intentionally oversized rank budget or undercounted term) to prove tests can fail.
- Review findings must cite exact source lines and generate a machine-readable summary of inputs and outputs.

## Future isolated hardware protocol (not run here)
- If ever validated on hardware, use a clean build on the dev machine, confirm exact native tensor inventory and per-rank allocation, then run isolated 3-rank tests with 8 sessions x 409,600 context, worst-case router inputs, prefix/snapshot restore, and MTP draft lengths; record cold/warm/queue TTFT, slowest-stream decode, p99, rolling-10s >=400 tokens, and exact greedy/sampled parity.

## Retention and fallback experiment
- Retain only the independent inventory, review artifacts, and falsifying tests under `work/d91/`. Delete generated caches and scratch. If E06 fails, retain the counterexample as a negative result and fall back to a capacity/traffic bound that is explicitly conditional on fewer sessions, shorter context, more ranks, or reduced native state replication. No silent fallback and no approval.

## Executed status after blind baseline
- Independent inventory: 77,432 tensors, 258,257,436,246 bytes (`240.52098 GiB`), exact match to `metadata.total_size`; 52 blocks (40 GDP + 12 sparse-MQA), 36 MoE + 4 dense + 12 mixer-only, one MTP DSA+MoE block.
- E06 winner reproduced under its own rules: pipeline cuts `[19,34]`, MTP rank 1, max step 23.967 GB, floor 23.626 GB/rank, peaks 108.222/102.359/90.535 GiB.
- Counterchecks in `work/d91/countercheck_e06.py` pass and show: expected routing is not a lower or worst-case bound; MTP depth-3 trunk/glue and shared LM head are undercounted; target verification rows for drafted tokens are absent; pipeline microbatches raise the bottleneck; serial hops are undercounted; memory omits required runtime/workspace/snapshot storage; `gather_workspace_tokens=32768` flips E06's own winner to V7 failure; TP=3 exceeds 128 GiB once runtime-scale workspace is included; current `reference-v8` runtime has hardcoded DeepSeek-V4.1 geometry and no ML5 support.
- Final verdict and detailed evidence are in `work/d91/REPORT.md`. No approval and no hardware claim.
