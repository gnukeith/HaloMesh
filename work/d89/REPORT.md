# D89 independent preliminary verification report (c05r2)

## Verdict

No falsifier found in this CPU-only review. The revised patch is preliminarily
consistent with its stated contract: for the tested single-run solo-prefill
`YocoPlan` cases, the layer-20 block wire exchange is suppressed only when no
compact-layer reader can consume that row interval, all three ranks derive the
same layout, token IDs and all status/error checks remain, and the
`do_attention_layer` declaration now matches its definition and old callers.
This is not an approval. Full HIP build/link, `test_runtime` execution, RDMA
[Local workflow details omitted.]
and mandatory independent review including independent reviewer is still required.

## Input and provenance

- Patch: `cycle/c05r2/c05-r2.patch`
  `sha256 e998b218dee8240244f70f81fb2b43c6c64877bff91730609a1c9e3b157f4f7a`
- Base: read-only `reference-v8/kernels`, copied to `work/d89/scratch/kernels`
  and patched only in that private copy (4 files changed, no input edits).
- Base file sha256:
  - `dist_index.hpp` `3096e654fba7dd8eb1a1b8935c353a6ef9a3c0dd310170e239d891cc2078b3e8`
  - `runtime_internal.hpp` `aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c`
  - `schedule.cpp` `d79114df96ad668d8490edee3700014c4be031dd3e6ac7fd9d13b86b2388364a`
  - `forward.cpp` `49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718`
- Patched file sha256:
  - `dist_index.hpp` `b6bfd0869e3129f20cc55f099c2a3ce6ecbefe91f930abde2c30f334f73f62fa`
  - `runtime_internal.hpp` `299b1558763e3a800c8b3b1756fd03a133e45aa961fe0deeb3cd5b1fce5a3688`
  - `schedule.cpp` `ac633ff73c23ed14de4d153b5b6927aa937d259076fc3f6191b156ecad6106e9`
  - `forward.cpp` `016a8718186667f4d899ac7757bf6a59ea12e54ced9a61f88053839ceee03527`
- Reviewer artifacts: `work/d89/harness.cpp`
  `cd82bdfdb9eb8a6091d6b98eb0c959308adbcb2c481abdc51114788e86f14545`,
  `work/d89/decl_check.cpp`
  `9e69f899ac8e8c411086ba77eba4ad322635de5f0c49720d69742a30122276b7`,
  `work/d89/PLAN.md`
  `8ecc356eb8bc56d16e58b58c4da34e1541928e87c40bc5b5bb5818e43e58370e`.

## What the change does

`forward.cpp:761` sets `wire_blocks = candidates && !(yoco && !batch &&
yoco->late_dead(base + row, count))`. When false on layer 20, frames carry only
the status word plus 512 token IDs (513 words/row, 1703 rows/rank/chunk) instead
of status + 512 tokens + 2048 block IDs (2561 words/row, 341 rows/rank/chunk).
Peer block copying is skipped; owned rows' blocks are still computed, copied to
host in `kBlockStageRows` (426-row) slices in the second peer slot, and checked
with the shared `validate_block_list`, folding any violation into the frame
status. `late_dead` (`schedule.cpp:59`) tests the interval
`[p0+row, p0+row+count)` against every compact layer-24 cone
`[begin(24, endpoint), endpoint)`. The revision adds
`const YocoPlan *yoco = nullptr` to the `do_attention_layer` declaration at
`runtime_internal.hpp:1962`, matching the definition at `forward.cpp:1021`.

## Commands and results

All commands ran as one job on CPU 6 with `ulimit -f 32768` and
`ulimit -v 460800` (450 MiB ceiling). Build:

```sh
cd work/d89
clang++ -std=c++20 -O0 -ffunction-sections -fdata-sections \
  -I shim -I scratch/kernels/runtime/include -I scratch/kernels/include \
  -I scratch/kernels/transport/include -I scratch/kernels/runtime/src \
  -I scratch/kernels/hip -c harness.cpp -o build/harness.o
clang++ -std=c++20 -O0 -ffunction-sections -fdata-sections \
  -I shim -I scratch/kernels/runtime/include -I scratch/kernels/include \
  -I scratch/kernels/transport/include -I scratch/kernels/runtime/src \
  -I scratch/kernels/hip -c scratch/kernels/runtime/src/schedule.cpp \
  -o build/schedule.o
clang++ -Wl,--gc-sections -pthread build/harness.o build/schedule.o \
  -o build/harness
```

Run (with `/usr/bin/time -v` for memory measurement):

```sh
/usr/bin/time -v timeout 150 taskset -c 6 ./build/harness \
  > build/stdout.log 2> build/stderr.log
```

Result: exit 0, `ALL TESTS PASSED`, elapsed 3.40 s, maximum RSS 245,108 KiB
(239.4 MiB), stdout 1,773 B, stderr 12,116 B (under the 32,768-block file limit).
The harness includes the patched production `forward.cpp` and links production
`schedule.cpp`; only HIP copies/stream syncs and device kernel entry points are
host stubs, while `index_queries_dist`, `index_queries`, `YocoPlan` methods, and
all `dist_index.hpp` layout/packing/validation functions are production code.

### Model and contract checks

- `[model] PASS combos=1944 rows=1716120 intervals=60264 partitions=15552`:
  - `YocoPlan::begin` cone containment checked for E = 0..1,048,576 sampled
    (every position to 200,000, then step 17): `begin(24) <= begin(28) <=
    begin(32) <= begin(36) <= E`.
  - 1,944 `YocoPlan` configurations across p0 = 0, 12,345, 32,768; selected rows 1..4096;
    total prompt tails; prefix values; 0/1/2 cuts; no/first/mid/last emit row.
    For every row, `late_dead(r,1)` matched the exact union of production
    non-kv_only `spans(24..36)` readers; no row read by compact layers was dead;
    no later compact layer read outside layer-24 spans.
  - Interval checks (`late_dead(a,b)` equals all rows in `[a,b)` dead) across
    whole/half/quarter/prefix/suffix/arbitrary windows: 60,264 checks.
  - Subwindow partition checks (whole vs ping-pong split vs 4-way split) for all
    four compact layers: 15,552 comparisons, identical row categories.
  - All inactive branches (enabled false, multi-slot, spec_verify, image rows,
    decode slot, zero total prompt, no late flag, nonzero row kind, count 0) kept
    blocks wired; full cut/prefix/emit capacity boundary stayed active.
- `[dist_idx] PASS chunks=73 block_lists=22`:
  - Stage slicing bounded for every owned row count 0..1703: token buffer fits
    `kPeerSlotWords`, each 426-row block stage slice plus offset fits
    `kHostScratchWords`; static_asserts hold.
  - Chunk layouts checked for critical counts between 0 and 8193 in both wire modes:
    row ownership partitions, offsets, byte lengths, 4-byte empty slice status
    words, per-rank caps and `kGatherBytes` bound.
  - `validate_block_list` matched independent copy of the old predicate for lens
    0..1,048,576, including corrupt first/order/padding/newest-pin cases.
  - `pack_frame`/`validate_chunk_frames` roundtrips over chunks with empty rank
    slices, all 3 local-rank views, clean tokens/blocks, and bad-page status
    propagation from a rank with zero rows in a tail chunk.
- `[pipe] PASS unequal collective counts across lanes`: production `PipeTurns`
  completed phases with lane counts (3,0,1,2) vs (1,2,3,0), matching the
  dead/live chunk-count asymmetry in ping-pong.

### Production `index_queries_dist` three-rank runs

Each run used three pthreads with per-rank production `Engine` state and a
synchronized in-memory `allgather_index_chunk` stub that verifies all ranks pass
identical offsets/bytes and performs the gather. Outputs were verified against
the deterministic kernel-stub contract (and control `yoco=nullptr` runs):
top-k tokens on all ranks, owner blocks on all ranks in dead mode, all-rank
blocks in live mode, and untouched invalid sentinels on non-owner dead rows.
Frame layouts were checked against production `chunk_count`/`build_chunk_plan`.

What ran:
- Live whole-step: counts 3, 4, 341, 1024, 1704, 2048, 4096. Every patched run
  used full frames, matched control frame bytes/chunks exactly, preserved
  tokens/blocks, and exercised live empty tails at 1024/2048.
- All-dead chunks: counts 4, 512, 1024. Token-only frames, tokens exact, owner
  blocks exact, non-owner rows left sentinel; compact consumer simulation logged
  zero readers.
- Split 4096 (prompt end cone starts at row 2048): ping-pong lane A
  `[0,2048)` dead (0 compact readers), lane B `[2048,4096)` live (2048 compact
  readers), subwindow dead/live, whole window live (4096-row call uses full
  wire, compact readers still exactly rows 2048..4095). This covers the
  boundary `hi == begin(24,E)` and kv_only rows 1920..2047 not calling
  `index_queries`.
- 5111-row all-dead step: 2 chunks; chunk 1 bytes `2052 / 2052 / 4` (rank 2
  empty status word) while bad-page status on rank 2 propagates to all ranks
  and corrupt block on row 1703 (rank 0 tail row) propagates protocol/fatal in
  both patched and control paths.
- Non-page-aligned start p0=33001: dead and live cases matched control/expected.
- Partial cache hit/cuts/prefix targets: p0=32768, cut at 33280, rows 0..511
  live and 512..1023 dead in subwindows; whole window stays live conservatively;
  far prefix/cuts make whole chunk dead; compact consumer logs matched cone.
- Emit boundaries: middle emit (row 3000) produced live cone rows 896..3000 and
  dead intervals before/after; emit at row 0 left only row 0 live.
- Error/status parity: bad page rank 0/rank 1, device nonfinite, invalid-arg,
  unknown fatal, corrupt token owner 0, corrupt block owner 0/owner 1, mixed
  bad-page+block, mixed bad-page+token, and tail corrupt block. Patched and
  control returned identical `HM_ENGINE_E_HIP` and identical `fabric_fatal`
  behavior on all three ranks.
- Guards: non-null `AttentionBatch` with active dead `YocoPlan` still used full
  wire frames; `index_queries` with `in_graph=true` and active yoco used local
  path with zero collectives; `n <= 512` identity path called
  `fill_identity_topk` with zero collectives; `index_queries_dist` rejected
  world_size=2 and rank=3 with `HM_ENGINE_E_PROTOCOL` before collectives;
  `dist_idx::eligible` rejected compact/in_graph/disabled/low-group/min-row
  shapes and accepted baseline shapes.

### Wire-byte observation (CPU layout only, no hardware speed claim)

Production transcript totals in the harness:
- count 4: dead 8,208 B vs live 40,976 B
- count 512: dead 1,050,624 B vs live 5,244,928 B
- count 1024: dead 2,101,248 B vs live 10,489,864 B
- count 5111: dead 10,487,776 B vs live 52,357,084 B
That is a 79.97% byte reduction for dead intervals (513/2561 words per row),
with extra local D2H syncs in dead validation slices. No tok/s or latency claim.

### Declaration/link revision

`decl_check.cpp` static_asserts the 13-parameter function pointer type, compiles
a 10-argument call (same shape as `tests/test_runtime.cpp:5016,5039`) and a
13-argument call. Its undefined symbol and the `T` symbol defined in
`forward.o` both demangle to:

```
hmrt::do_attention_layer(hmrt::Engine&, hmrt::ModelWeights::LayerW&, int,
unsigned int, unsigned short const*, std::span<hmrt::Run const, 18446744073709551615ul>,
unsigned int, unsigned short const**, hmrt::OutputReduction*, hmrt::ProjectionSlice,
bool, bool, hmrt::YocoPlan const*)
```

So the missing default is fixed and old 10-argument callers resolve to the
definition at the symbol level. Only the source call sites in the supplied
tree were checked (`runtime_internal.hpp`, `forward.cpp`, `test_runtime.cpp`).

### Source audit of readers and lifetime

- `cand_ids` candidate blocks are consumed by `index_queries_chunk` only when
  `compact` (`layer > 20`, `forward.cpp:684`), and `is_index_source` restricts
  layer-24+ index sources to 24, 28, 32, 36. `late_dead` uses the layer-24 cone
  that contains those layers' narrower cones.
- Layers 21..23 have `idx_src == false` and do not call `index_queries`; they
  retain token `topk_pos` via the still-wired token frames.
- Other `cand_ids` references are writes or separate scratch reuse:
  `spec.cpp:863/883` writes then reads its own `dfly_shortlist` scratch in
  `dfly_draft_batch`; `prefix.cpp:509` zeroes; `runtime_ops.hip` writes during
  selection/identity fill; `dspine2.cpp` uses separate `dspine2_cand_ids`.
  No prefix/snapshot reader of layer-20 `e.cand_ids` was found.
- `plan` serialization includes slot prefix cuts/target/total prompt/late flags
  (`engine.cpp:1549-1555,1656-1662`), so active solo-prefill `YocoPlan`
  endpoints are derived from broadcast plan fields before forward.

## Tested limits and untested branches

Tested limits:
- CPU-only host execution with fake HIP header (`shim/hip/hip_runtime.h`),
  host `hipMemcpyAsync`/sync stubs, and deterministic `hm_index_iu8`/
  `hm_select_tiled*` stubs. No HIP build, device, compute node, network, or
  other agent was used.
- Max memory observed 245,108 KiB RSS under 450 MiB virtual ceiling; max test
  count in production runner 5,111 rows (8,192 tested only in header chunk
  plans because full per-rank `cand_ids` buffers would exceed the ceiling).
- Model sweep is finite (1,944 configurations), not an exhaustive proof over
  all 32-bit values or every legal engine plan.

Untested or source-audit-only:
- Full HIP compile/link of `test_runtime` and actual execution of its layer
  tests; only the declaration/default symbol match was checked.
- Real device kernels (`hm_index_iu8*`, `hm_select_tiled*`) and real HIP graph
  capture/CpProgram replay. `index_queries(..., in_graph=true)` and
  `dist_idx::eligible(in_graph=true)` were host-tested; `YocoPlan` requires
  prefill (`kind==1`) while `graph_eligible` requires decode (`!kind`), so graph
  paths cannot activate dead mode as written.
- Real RDMA/transport collectives, worker thread, `PipeState` dual-lane
  interleaving, and timeouts; only synchronized in-memory allgather and
  production `PipeTurns` host test were exercised.
- Full `target_layers`/`do_attention_layer` path (requires kernels); compact
  consumer checks called production `index_queries` local path directly for
  rows in `spans`, and kv_only skipping was verified by source and model.
- Actual prefix capture/snapshot dynamic lifetime; verified by source audit of
  `cand_ids` references only.
- Compact-layer numerical outputs and sampled/greedy parity; fake kernels fill
  valid IDs and log row consumption, they do not compute real attention.
- Attention layers 21..23 behavior beyond source audit that they use
  `topk_pos`, not `cand_ids`.
- Multi-run `AttentionBatch` actual multi-slot flow; a synthetic one-entry
  non-null batch guard was tested (wire stays full).

## Mutation controls

Throwaway mutant builds (not kept) confirmed test sensitivity:
- Replacing `late_dead` body with `return true` caused
  `FALSIFIER: late_dead true for a compact-layer indexed row` and exit 1.
- Removing the dead-path local block-validation loop from `forward.cpp` caused
  `FALSIFIER: 5111 dead tail corrupt block not error` and exit 1.

## Retention and fallback

Preliminary recommendation: retain for further review, subject to full HIP
build/test_runtime and hardware parity gates; no self-approval. Fallback if any
later gate fails: restore always-wire blocks (or restrict dead mode further).
The change should not be treated as an end-to-end performance win until
measured on the isolated hardware protocol in `PLAN.md`.
