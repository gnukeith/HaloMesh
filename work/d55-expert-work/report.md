# D55 expert-work accounting: source trace, optional ledger, CPU oracle

Scope: developer-only source analysis and CPU simulation from `reference-v8/`
plus `delta_vs_v8.patch`. No GPU, service, network, archives, target files,
model files, runtime edits, monitoring flags, commits, or performance claims.
All byte counts below are logical native-layout payload bytes, not measured
DRAM or cache traffic.

## 1. Pre-registration

### Hypotheses
- H1: `DecodeSchedule::count` and `long_count` are not a general per-step MoE
  work count. They cover one dedup dispatch, exclude the shared expert, and
  omit grouped tile multiplicity, repeated native-BF16 shared reads, and the
  M1/draft/bench paths.
- H2: An opt-in, kernel-side cumulative ledger can count exact matrix reads,
  projection reads, distinct routed experts, read multiplicities, real rows,
  and padded row slots for successful dispatches without extra host-device
  synchronization and without changing default kernel code paths.
- H3: Total active per-step work is exact; accepted-only work and per-stream
  work inside a mixed batch are not decomposable without changing the dispatch.
  Active target work is bounded below by an accepted-row fresh-dispatch
  counterfactual and above by one M1 bundle per active row, but a combined
  batch can cost more than the sum of separate pure batches when it crosses
  `grouped_min`.
- H4: Graph capture/replay and dual-lane prefill preserve exact counts if the
  ledger lives in device memory and is updated by executed kernels; host-side
  capture-time snapshots and per-layer scratch reads are invalid negative
  controls.

### Assumptions
- Default model geometry: target 40 layers, `kHidden=5120`,
  `kMoeInter=2304`, expert hidden `kMoeInter/3=768`, 384 routed experts, topk 6;
  draft layers 3, 128 experts, topk 3; default `grouped_min=65`.
- Padded target path: grouped `slice.original >= grouped_min`, chunks of 4096;
  dedup path: `slice.original < grouped_min`, chunks of 64, with M1 persistent
  when `tile.original <= 1`; target shared expert is FP8; DFly draft shared
  expert is native BF16; MTP/DSpine2 shared is FP8.
- Valid routes only (distinct IDs per row, in range); successful kernel
  execution. Failed launches are discussed separately.
- U2 exception directory occupancy is supplied explicitly when present; no
  assumption that U2 is always smaller than raw scales.
- No cache, coalescing, L2, LDS, or wall-clock modeling.

### Counterexamples to reject naive models
- C1: Grouped prefill with 4096 rows over all 384 experts reads each routed
  expert once but reads the shared FP8 expert 64 times. Distinct count plus one
  shared read undercounts the shared side.
- C2: Two separate 40-row decode batches each cost one dedup layer bundle
  (49,409,280 bytes). Their combined 80-row batch crosses `grouped_min` and
  costs 211,622,400 bytes, more than the 98,818,560-byte sum. Mixed-stream work
  cannot be replaced by a sum of pure-stream estimates.
- C3: Native BF16 shared dedup at 63 rows uses `M=16`, so the shared expert is
  read 4 times (113,172,480 bytes for topk 3); non-native FP8 shared is read
  once (30,608,640 bytes). Route count alone misses both layout and repeat count.
- C4: A one-row YOCO FFN span under an original 4096-row slice takes the grouped
  path, not M1. It has the same logical bytes as M1 (49,409,280) but 153 padded
  row slots instead of 0.
- C5: A one-row dedup call can occur when `tile.original=64` and `tile.offset=63`.
  Path selection must use `tile.original`, not `cnt` or `rows`.
- C6: Dense U2 exceptions can make the logical payload larger than raw scales
  (184,800 scale-core+aux bytes versus 122,880 raw scale bytes per matrix).
- C7: Replaying a captured graph with new routing makes capture-time expert
  counts stale; cumulative kernel-side counters update correctly.
- C8: Reading `DecodeSchedule` after a layer/step gives only the last overwritten
  scratch state, not the sum over 40 layers.

### Retain/reject criteria
- Retain the design only if the oracle proves all source-layout byte formulas,
  path selection thresholds, graph/dual-lane/scratch invariants, bounds, and
  privacy allowlist, with counterexamples producing the expected divergence.
- Reject any mechanism that needs a new host-device synchronization, modifies
  default kernels, requires host reads of prompt/token/request IDs, or claims
  accepted/per-stream attribution from shared reads.

## 2. Execution-path trace

| Path | Source facts | Expert-work consequence |
|---|---|---|
| Grouped WMMA prefill | `forward.cpp:1530` selects by `slice.original >= grouped_min`; chunks of 4096 (`runtime_internal.hpp:236`); `grouped_schedule` builds one tile per `expert_rows(p.m, p.experts)` (`linear.hip:1458-1498`, `grouped.hpp:107-110`). Shared launch is always 64-row tiled (`linear.hip:1900-1901`). | Count per expert = `ceil(span_e/Rows)`, not distinct experts. Shared count = `ceil(m/64)`. Weight reads cover full matrices even for partial last tiles. Padded row slots = `tiles*Rows - real_rows`; shared uses `Rows=64`. |
| Dedup decode (DP) | `forward.cpp:1579-1601`; `build_schedule` writes `count` and `long_count` (`linear.hip:1949-1997`); variant table at `linear.hip:2490-2503`. | Routed distinct expert is read once per projection; `long_count` only routes split short/long lists to different kernels. Shared non-native is read once; native BF16 is read once per `M`-row tile. |
| M1 persistent | `forward.cpp:1609-1619`; `launch_moe` (`linear.hip:1340-1395`); kernels `moe_fast_w13_all` and `moe_fast_w2_routed` (`linear.hip:967,1221`). | Six routed experts (valid distinct topk) plus shared, each once per projection. No dedup across rows, but M=1. `fused_m1` only changes when routing/quant runs (`forward.cpp:1572`). |
| Strict persistent | `persistent` (`linear.hip:848`), API `hm_moe_persistent`; not used by `do_ffn`. | Each row-slot reads all three projections, including repeated experts across rows and shared per row. |
| Draft paths | DFly `draft_moe` (`spec.cpp:729-750`, BF16 shared from `loader.cpp:169`); MTP `mtp_moe_top3` (`spec.cpp:326-351`); DSpine2 `dspine2_moe_top3` (`dspine2.cpp:69-111,1716`). All chunk rows by 64. | Topk 3 dedup family. DFly has native BF16 shared and is the path where `ceil(m/M)` shared reads appear. MTP/DSpine2 use FP8 shared once; U2 routed allowed. |
| Graph capture/replay | `graph_eligible` (`forward.cpp:1646-1650`), stage graph (`forward.cpp:1969-1977`), CP graph (`forward.cpp:2178`), MR-FFN graphs (`forward.cpp:1743-1814`, `multirun_ffn_graph.hpp:393-548`). MR-FFN rejects rows >= 65 (`GroupedPath`). | Captured node keeps fixed row shape and mode; routing, IDs, and logits are dynamic inputs. Replay reruns route/schedule/MoE kernels. Device-side counters must live outside scratch and accumulate on replay. |
| Dual lane prefill | `split_prefill` (`runtime_internal.hpp:1735`), `dual_prefill` (`forward.cpp:2010-2055`), lane B separate Engine/scratch, main stream waits on lane-B done event; `ComputeLane` joins host side (`pipeline.hpp:25-55`). | Both lanes dispatch MoE for disjoint row ranges. A main-engine-only count misses lane B; a shared device ledger with both lanes or a lane-B ledger copy is required. |
| YOCO skipped path | `YocoPlan::spans` (`schedule.cpp:67-86`); `if (part.kv_only && ffn) continue` (`forward.cpp:1858`). | Late layers omit far-past rows and skip FFN on KV-only spans. Only non-KV-only spans reach `do_ffn`; YOCO can shrink `rows` while `slice.original` stays large, forcing grouped dispatch on tiny active spans. |
| Bench-only paths | `hm::bench::dedup` with `split_k` (`linear.hip:2561-2564`), `shared_split` (`linear.hip:1175-1189`). | Not used by runtime. If enabled, shared W1/W3 are read once per `M`-row tile across two K-disjoint parts while W2 stays once (`bench_split_shared_projection_reads`). |
| Delta telemetry | `delta_vs_v8.patch` adds timing/acceptance fields (`spec_telemetry.hpp`) around `run_step` and verification. | Useful for committed/accepted denominators, but it contains no expert identity/read/projection ledger. No delta file was modified. |

## 3. Logical-byte model (exact source layouts)

Target matrix shapes: `w1,w3 = [768,5120]`, `w2 = [5120,768]`; every matrix has
`N*K=3,932,160` weights. Sources: `runtime_internal.hpp:36-52`,
`forward.cpp:1561,1584,1606`, `loader.cpp:169,349-375`.

- Routed MXFP4 raw: `data=N*K/2` bytes, `scales=N*(K/32)` bytes, total
  2,088,960 bytes per matrix; 6,266,880 per routed expert bundle (w1+w3+w2).
- Shared FP8: `data=N*K`, scales `ceil(N/32)*(K/32)`; 3,936,000 per matrix;
  11,808,000 per shared bundle.
- Native BF16 shared (DFly): `2*N*K`; 7,864,320 per matrix; 23,592,960 per bundle.
- Routed U2 (`loader.cpp:1179-1219`, `packed.hpp:52-63`): keeps MXFP4 data
  (1,966,080) and packs scales into `4*ceil(scales/16)` code bytes (30,720 at
  default geometry), plus optional directory:
  `pages*4 + records*8 + values` stored, where `values` includes one sentinel.
  A full-matrix read touches all code words, all page offsets, all nonempty
  page records, the referenced prefix of the reserved zero page
  (`empty_page_max_span` masks, 0 if every page is nonempty), and
  `values-1` exception bytes. Header (56 bytes, including the 4-byte LUT) is
  read at bind/descriptor setup, not per matrix read. Canonical logical read
  bytes = data + scale-core + touched directory; header/LUT are reported
  separately as storage metadata. No-exception U2 is 1,996,800 per matrix
  (5,990,400 per routed bundle). Dense exceptions can exceed raw scales.
- `logical_read_bytes` counts each unique payload element of a full matrix read
  once. It deliberately does not count duplicate source-level loads of shared
  scale/code words, cache lines, or measured traffic.

## 4. Smallest optional nonblocking mechanism

Do not edit runtime for this study. The proposed optional mechanism is:

1. **Compile-time opt-in instrumentation only.** Instrumented kernel variants
   are separate template instantiations or a separately compiled variant set.
   Default kernels and default launch sites remain byte-for-byte on the old
   path. Activation is an explicit opt-in handle attached to the Engine, not an
   environment monitoring flag. No default behavior or build cost.
2. **Kernel-side hooks only where identity/read multiplicity is dynamic.**
   - `build_schedule` dedup variants: one existing per-distinct-expert writer
     adds routed expert ID read count (1) and real row count (`list.count`) to
     the ledger. Covers unfused, fused, small, route, U2, and topk3 variants,
     including graph replay.
   - `grouped_schedule`: single CTA already visits every tile; add tile
     multiplicity, real rows, and padded row slots per routed expert, plus
     shared tile count (`ceil(m/64)`) and rows.
   - M1 persistent kernels (`moe_fast_w13_all`, `moe_fast_w13`, shared
     variants, `moe_fast_w2_routed`): one designated column block/thread per
     `(row, slot)` marks routed identity/read count and projection reads;
     shared is counted once per launch/tile. Strict `persistent` can use the
     same designated-job hook if bench/API coverage is wanted.
   - No hook in default variants. No per-load counters, no host ID readback.
3. **Ledger layout.** Fixed device buffer, allocated once when enabled:
   - Scalar cumulative counters per `(role, layer, phase, projection)`:
     routed matrix reads, shared matrix reads, real rows served, row capacity,
     padded slots. Role is target/draft kind; phase is prefill/plain/verify/
     draft; projection is W1/W3/W2. Layer and role are model structure, never
     request data.
   - Per-`(role, layer, expert_id)` cumulative `reads` and `real_rows` arrays.
     IDs stay on device/internal only. They are used to derive distinct counts
     and read-multiplicity histograms; no prompt, token, sequence, request, or
     slot identifier is stored.
   - Shared expert is separate scalar accounting, not an expert ID array entry.
   - Default-size bound: 40*384 target entries plus three draft families of
     3*128 entries is 16,512 identities; two uint64 arrays are about 264 KB of
     optional device memory, plus scalar counters. This is opt-in memory, not
     host-side per-request state.
4. **Snapshots with zero new synchronization.** Counters are cumulative and
   never reset. Host enqueues asynchronous D2H copies of the fixed ledger into
   pinned host slots at step boundaries; the copy is ordered before an existing
   sync (`readback_args -> sync_producer`, `forward.cpp:508-514`,
   `collectives.cpp:122-153`, or existing lane/stream fences). Host consumes
   snapshots only after that existing sync, subtracts the previous snapshot,
   and computes per-step bytes and histograms. Target work can be snapshotted
   at the existing head readback; draft proposal work is snapshotted after
   proposal and consumed at the next existing sync or teardown. No
   `hipStreamSynchronize`, event wait, or blocking read is added. A bounded
   ring coalesces only with an explicit gap marker if no sync occurs for a
   long interval; per-step exactness then ends at the gap, not silently.
5. **Graph and dual-lane safety.**
   - During HIP graph capture the ledger pointer and per-node `(role, layer,
     phase)` constants are captured; each replay increments the same cumulative
     counters. No graph update, host query, or counter reset is needed.
   - Both dual lanes write one shared device ledger. The existing lane-B done
     event is awaited on the main stream before later kernels, so a snapshot
     copy enqueued on the main stream after the dual-lane wait includes both
     lanes without a new sync.
   - MR-FFN capture executes once on replay; warm-after-fence only changes table
     state, so no double count.
6. **Noise bounds / exactness conditions.** Counts are exact for successful
   dispatches. Device atomics are one per distinct expert/tile or designated
   CTA, not per weight load. On failed/aborted kernels, hooks count attempted
   dispatches, not partial per-load traffic; failed-step work may merge across
   a sync boundary if no existing sync occurs at failure. U2 directory aux is
   exact only when occupancy counts are known; the ledger does not read the
   directory per step.

## 5. What is impossible to attribute

- **Accepted-only expert reads inside a verify batch.** One expert read serves
  all rows in a list/tile, which can mix accepted prefix rows and rejected
  draft rows. The actual read cannot be split. The accepted-only counterfactual
  in the oracle is a re-dispatched lower bound, not a decomposition.
- **Per-stream/per-token causal cost in a mixed batch.** Dedup union and shared
  reads serve multiple sequences; row-weighted or token-weighted division is a
  convention, not an exact read count. Combined dispatch can also change mode
  at `grouped_min` and cost more than the sum of pure batches (C2).
- **Measured DRAM, L2, or instruction traffic.** Cache hits, duplicate scale or
  code-word loads, coalescing, nontemporal loads, LDS reuse, and stream overlap
  are not known from schedule counts. One logical matrix read is not a DRAM
  transaction count.
- **Failed/partial kernel work.** Schedule and tile-start hooks cannot resolve
  how many individual weight loads completed inside a failing CTA; per-load
  instrumentation would be required and is not proposed.
- **Draft work to the token it eventually helps.** Draft MoE work in one step
  proposes future tokens; rejected drafts still incur work. Only proposal-step
  totals and an amortized ratio against committed tokens are exact.
- **Skipped-row work.** YOCO skips produce zero executed MoE work; counters can
  report executed work and active rows, but cannot infer how much work the
  skipped rows would have cost without a counterfactual model. The oracle's
  `yoco_spans` makes that skip explicit.
- **Exact per-step attribution without any existing sync boundary.** If work is
  enqueued and the engine never reaches an existing host sync, the last async
  snapshots are not host-readable until teardown/drain; a per-step split before
  that would require an added sync, which the design rejects.

## 6. Oracle, tests, and verification

Files in this directory:
- `oracle.py`: CPU-only layout bytes, U2 directory model, dispatch selector and
  variant table, grouped/dedup/M1/strict models, YOCO spans, verify prefix
  attribution, cumulative ledger, graph/stale-capture simulation, boundary
  snapshots, privacy-bounded summary.
- `test_oracle.py`: 25 deterministic CPU tests.
- `reproduce.sh`: single-core reproduction command.

Verification ran on CPU core 2 with
`PYTHONDONTWRITEBYTECODE=1 taskset -c 2 python3 -m unittest -v test_oracle.py`.
All 25 tests pass. The tests cover exact layout values, U2 no-exception and
exception cases, dense U2 exceeding raw, all dedup variant boundaries from
`launch_dedup`, grouped row-tile boundaries and shared repeats, native BF16 vs
FP8 shared, M1 vs grouped padding, `slice.original`/tile selector edge cases,
pure/spec/verify bounds, the mixed-stream pure-sum counterexample, YOCO skip
spans, graph replay vs stale capture, scratch overwrite negative control,
boundary snapshot ordering, dual-lane aggregation, and privacy allowlist.

Representative exact literals asserted: raw routed bundle 6,266,880; FP8
shared bundle 11,808,000; BF16 shared bundle 23,592,960; M1 target layer
49,409,280 (40 layers 1,976,371,200); grouped 513-row layer 1,347,114,240;
distinct 384-expert uniform 4096-row grouped layer 3,162,193,920; mixed 80-row
counterexample 211,622,400 vs two pure 40-row batches 98,818,560; native
topk-3 63-row draft layer 113,172,480 vs non-native 30,608,640.

Status: retain the source trace, oracle, and optional ledger design; no runtime
code, flags, performance claim, deployment, or approval is produced here.
