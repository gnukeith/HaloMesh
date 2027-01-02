# C09 blind review plan

## Exact target
- Pin: manifest `9fc05aa21741ee95263307fd944c10c6308ab75699883e4a450d73e13310386f`, patch `4f15f23f7a941f8e07ebd19b4fd873e0656ed150d41b100ec65c6854361970e2`.
- Change: layer20 candidate blocks stay off wire when one solo-prefill YOCO call has no layer-24-cone row; blocks are still validated locally in 426-row slices and folded into the wire status. IDs also move device->mapped frame via 2D copy, host stamps zero status.

## Current full path and cost (base)
- Per dist call: index kernel -> raw_err copy -> stream sync -> per chunk (cap 341 layer20 rows/rank): D2H tokens(512)+blocks(2048) -> sync -> CPU pack_frame -> RDMA allgather (3.5 KB? actually 10,244 B/row) -> validate all 3 rank slices -> H2D peers -> trailing sync.
- For N=4096 dead rows: 5 chunks, ~52.4 MB wire, 10 stream syncs, full CPU pack/readback.
- Candidate dead: cap 1703 rows/rank -> 1 chunk, 2052 B/row on wire (~8.4 MB), top-k D2D into mapped frame, blocks staged D2H/validate in ceil(own/426) syncs (1366 -> 4), 1 publication sync + 4 stage =5 syncs, status word carries violations.
- Candidate live: cap unchanged 341, D2D scatter replaces D2H+CPU pack, sync shared with publication/post-H2D.

## Assumptions to falsify
1. `begin(L,E)` nondecreasing for L>=24, so layer24 cone covers 24/28/32/36 live spans; `late_dead` exact w.r.t. actual spans for all endpoints/p0/microbatch bases, and all 3 ranks derive identical `wire_blocks`.
2. Direct scatter+stamp == old pack_frame byte-for-byte incl. empty slices, both strides, multi-chunk, local_status/dead_status padding.
3. Dead local slice validation covers owner rows once, source/length indexing correct; every wire-block violation/node status reaches every rank with same fail/return/fabric_fatal behavior.
4. Unwritten remote dead cand_ids are never read this step by compact layers or draft.
5. No gate weakening: greedy/sampled outputs (topk positions/blocks) identical; bitwise frame parity for live path, error-class parity for faults.

## Minimal disproof / executable artifact
- Host C++ harness binding actual pinned `dist_index.hpp` + `schedule.cpp` YocoPlan: exhaustive/random endpoint/plan/chunk/rank emitter; compare base model vs candidate model bytes/topk/cand_ids/status for valid+faulty inputs; mutate late_dead boundary, cone layer, stride, source offset, slice cap, status folding, pack/stamp; all mutants must fail.
- Check defaults and reachability: dist_index default 0; YOCO requires slot kind1+late_flags; no omission in decode/multi-run/spec/image.

## Counterargument / limits
- No hardware timing; 2D pitched D2D efficiency, host stamp cacheline misses, 426-row serial D2H validation stalls unknown.
- No new tests in patch; existing test_yoco does not cover late_dead/frame parity.
- Straddling calls send full blocks; layer24 liveness constant unlinked to `kIndexSources` except comment.

## Hardware protocol (future, no auth here)
- CPU0-only host build; host unit+mutant tests; then single dev build, parity on injected bad block/page/nonfinite, cold 32K/65K/409K prompt with/without cuts+resume; report wire bytes, sync count, D2H/D2D MB, layer20 wall, p50/p99 TTFT and tok/s; fallback env HALOMESH_DIST_INDEX=0 (and YOCO off) verified same tokens.

## Retention
- Keep only if live-path bitwise parity green, dead-path bitwise live outputs/error status green, and measured layer20+TTFT gain survives 2D-copy costs; otherwise keep late_dead-only or drop direct produce.
