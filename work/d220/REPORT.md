# D220 REPORT — Bind the repaired merge to attainable runtime shortlist widths

**Decision for coordinator A (and P7 timing consumer).** Y20's unordered fast path is
reachable in production only at the fixed pass-1 width `k_per_rank = k_out = 1024`,
with `rows = 8 * bs` (`bs` = participating sessions in one greedy-temperature group,
1..16). The ordered spine merge is reachable only at `k_per_rank = k_out = 16`,
`rows = 7 * bs`, and is **always generic** (`ordered=true`). Narrow y12-style shortlist
widths (`k_out < 1024`) are **not runtime-attainable**: `k_cand` is the constant
`kDspine2Pass1TopK`, passed as both `k_per_rank` and `k_out`, and no runtime knob changes
it. Therefore reject any ~0.35ms claim that requires narrow `k_out`, an ordered fast
path, or rows outside `8*bs`/`7*bs`. A full-width `k=1024` unordered pass-1 fast path is
reachable, but host timing on the P7 critical path is A/P7 scope and is not claimed here.

Evidence level: **L1 source math + L2 deterministic host simulation** (call table and
byte arithmetic). No hardware, HIP build, model weights, service, network, or timing run.

## 1. Inputs, pins and missing-input report

Verified at start and end by `run.sh`:

| Input | Pin / check | Status |
|---|---|---|
| `cycle/pinned/y20/manifest.sha256` | sha256 `8d4acbe2ecc0dee8768435ad846d61fd8ce0e0d446a82f07952c72d67cbca1e1`; `sha256sum -c --quiet manifest.sha256` | PASS (rc=0) |
| Y20 candidate `runtime/src/dspine2.cpp` | `32d1685fa78009bb1aa58cce11a5be99acf3ba224972db52615ec23366c75c10` | PASS |
| V / y20 base `runtime/src/dspine2.cpp` | `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`; `diff -qr V y20/base` rc=0 | PASS |
| Y20 candidate vs base | differs only `runtime/src/dspine2.cpp`, `runtime/tests/test_runtime.cpp` | PASS |
| `Q/y12` | PLAN, source.sha256, summary.csv, logs present; base hash matches V, candidate `65f119...` differs from Y20 `32d168...` | PRESENT (no manifest) |
| `Q/d179` | delivered manifest verifies rc=0; `run.sh` references `inputs.sha256` which is **absent** from the delivered directory | PARTIAL; reported, not blocking |
| V = `reference-v8/kernels`, H = `reference-v8/control-plane` | accessible; pinned files in `inputs.sha256` | PASS |
| Our `inputs.sha256` | 33 read-only inputs; `sha256sum -c --quiet` before and after | PASS |

No other workspaces were accessed. No engine, tracked, global, or pinned input was edited.

## 2. Executable call-table generator and command

Artifacts in `work/d220`: `PLAN.md`, `d220.cpp`, `run.sh`, `results.txt`,
`inputs.sha256`, `REPORT.md`, `manifest.sha256`.

```sh
cd work/d220
bash run.sh
```

`run.sh` sets `ulimit -c 0 -f 16384 -v 665600`, `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=$HERE`, `LC_ALL=C`; verifies the Y20 manifest and our `inputs.sha256` before and
after; compiles under
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 taskset -c 10`
with `g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`;
runs the binary under the same lock/core; writes `results.txt`; removes the binary.

`d220.cpp` reads pinned source, extracts every constant/default/predicate from exact
source lines (aborting on any missing line or changed literal), then emits the call table.
Observed run: exit 0; `CHECKS failures=0; RESULT: PASS`; `results.txt` sha256
`ababec5285c29c8a45503d663d617d5947d8e008ee3d3a2cef3f8f4f6083fa9b`; two consecutive
runs byte-identical. `/usr/bin/time` on `bash run.sh` (including compile):
`elapsed=3.54 maxrss_kb=317396` (g++ compile peak; binary run is tiny). Persistent
scratch is only the text artifacts in `work/d220` (~120 KiB), below the 256 MiB limit.

## 3. Trace from startup/config/incoming batch/draft planner to dspine2 merges

All line numbers below are from the pinned sources and are also printed in
`results.txt` SECTION 1 (`SOURCE_CITATIONS`).

### 3.1 Engine startup and config
- Drafter selection is mutually exclusive: `loader.cpp:2030,2032,2038,2039,2246`.
  `HALOMESH_DSPINE2_INDEX/SHARD` loads DSpine2; `HALOMESH_DFLY_INDEX/SHARD` loads DFly;
  both set returns `HM_ENGINE_E_INVALID`; neither set loads neither (DSpark path).
  DSpine2 is bound via `bind_dspine2` only when `use_dspine2` is true.
- Runtime option defaults (`runtime_internal.hpp:1515-1530`): `suffix_limit=128`,
  `suffix_min=4`, `dspine2_k=8`, `dspine2_min_cum_prob=0.30`, `dspine2_batch_save=false`,
  `spec_max_active=3`, `spec_multi_k=2`, `adaptive=true`, `hip_graphs=true`,
  `cp_graph=false`, `rdma_zero_copy=true`.
- Runtime env ranges extracted from `engine.cpp`: `HALOMESH_DSPINE2_K=[1,8]`,
  `HALOMESH_SPEC_MAX_ACTIVE=[1,256]`, `HALOMESH_SPEC_MULTI_K=[0,8]`,
  `HALOMESH_SUFFIX_MAX_K=[0,512]`, `HALOMESH_SUFFIX_MIN_MATCH=[4,12]`,
  `HALOMESH_HIP_GRAPHS=[0,1]`, `HALOMESH_CP_GRAPH=[0,1]`,
  `HALOMESH_BATCH_SPEC_ADAPTIVE=[0,1]`, `HALOMESH_RDMA_ZEROCOPY=[0,1]`;
  `HALOMESH_MULTIRUN_FFN_GRAPHS` allowlist `{0,1,2}` (`multirun_ffn_graph.hpp:37-50`).
- Graph constraints: `cp_graph=1` requires `hip_graphs=1` and `rdma_zero_copy=1`
  (`engine.cpp:1304`); `mr_ffn` table exists only in the `hip_graphs` branch
  (`engine.cpp:1309,1312`). `dspine2.cpp` contains no `hip_graphs`, `cp_graph`, or
  `multirun_ffn` token, so graph controls do not change merge calls.

### 3.2 Incoming batch and control-plane mode controls (H)
- H `HALOMESH_SPEC_ENABLED` defaults **false** (`main.rs:292`) and becomes
  `SampleParams.flags` bit0 (`ffi.rs:2820`). With bit0 clear, `plan_drafts` skips every
  session (`spec.cpp:1152`) and no DSpine2 merge is reached.
- H sampling validation (`wire.rs:237-247`): temperature default 1.0, range `[0,2]`;
  top_p default 1.0, range `(0,1]`; top_k default 0, max 129280.
- H decode slots set `kind=HM_STEP_KIND_DECODE`, `flags=HM_STEP_FLAG_EMIT`,
  `token_count=1` (`ffi.rs:3912-3913`). Mixed batches may add one prefill slot; the
  draft planner collects requests from emitted decode/prefill slots, so DSpine2 sees
  requests, not raw incoming slot count.
- H seed drafts are gated by `spec_enabled && seed_drafts` (`ffi.rs:4826`); setting
  `HALOMESH_SUFFIX_MAX_K=0` disables `ext.seed_drafts` (`ffi.rs:1994-1995`). Runtime
  `apply_external_seed` marks the session `suffix_hit=true` (`spec.cpp:1078-1087`), and
  `pack_drafts` skips `suffix_hit` (`spec.cpp:1124`), excluding it from DSpine2.
- H `DraftNode.depth` / `eco_spec_select` (`speculation.rs:352-470`) is **not wired to
  the live backend**: no call in `ffi.rs`, `http.rs`, `scheduler.rs`, or `main.rs`.
  It does not reach `dspine2.cpp`. Runtime "depth" below is the per-session granted draft
  count (`DraftBatch` slot count).

### 3.3 Draft planner to DSpine2Batch
- `step_plan_build` (`engine.cpp:1688-1725,1868-1880`) sets spec verification and
  `deferred` (`spec.cpp:1242-1243`).
- `spec_greedy(sp)` is `!(temperature > 0.f)` (`spec.cpp:24`). Temperature splits
  `run_drafts_budgeted` into `greedy=true` then `greedy=false` groups
  (`spec.cpp:1435,1443`).
- `plan_drafts` (`spec.cpp:1134-1199`): learned cap is
  `min(remaining, draft_cap(...), dspine2_k)` (`spec.cpp:1179-1180`); suffix/external
  seeds skip learned drafting (`spec.cpp:1159-1167`); `dspine2_k` default 8.
- `draft_cap` (`runtime_internal.hpp:657-677`) extracted literals: `active<=1` or
  `adaptive=0` -> 512; `active>spec_max_active` -> 0 for learned; `limit=min(8,
  spec_multi_k)`; backed-off probe returns 1 only on probe step, else 0; EMA thresholds
  1.75 -> 1, 2.3 -> 2, else `max(2, ema*2)` capped by `limit`.
- `allocate_drafts` (`spec.cpp:1096-1117`) shares `kSpecBatchRows(576) -
  max(active, requests)` budget by EMA weight; for S<=8 and depths<=8 the budget never
  binds, but it is included in validation.
- `pack_drafts` skips `k==0` and `suffix_hit` (`spec.cpp:1124`), adds one `DraftBatch`
  slot per participating session (`spec.cpp:1128`).
- `run_drafts_budgeted` (`spec.cpp:1431-1473`) builds `Dspine2Batch` groups up to
  `kDspine2Slots=16` and calls `dspine2_draft_batch`. `Dspine2Batch::add` rejects
  `count==0` or `count>8` (`runtime_internal.hpp:812`); `rows()` is always
  `size * 8` (`runtime_internal.hpp:810`), independent of per-session depth.
- Phase transition: with default `suffix_limit=128`, `plan_drafts` defers offers
  (`spec.cpp:1212`) and `forward_execute` calls `resolve_drafts` at start of the next
  verification step (`forward.cpp:2771-2772`). With `suffix_limit=0`, offers pack
  immediately and `propose_batch` runs DSpine2 at the end of the step
  (`forward.cpp:3036`). Both were emitted in `results.txt`.

### 3.4 Every call into dspine2.cpp merges
Only `dspine2_allgather_topk` calls `dspine2_merge_topk` (`dspine2.cpp:64`). Production
call sites:
1. `dspine2_spine_hop` (`dspine2.cpp:236-239`), ordered default `true`
   (`dspine2.cpp:36`), `snd_rows = bs*(8-1) = 7*bs` (`dspine2.cpp:178`), `k=16`;
   called on stages 1 and 2 (`dspine2.cpp:1882,1901`) => **2 ordered merges per
   `dspine2_draft_batch` call**.
2. `dspine2_draft_batch` pass 1 (`dspine2.cpp:1987-1988`), ordered `false`,
   `k_cand = kDspine2Pass1TopK = 1024` (`dspine2.cpp:1947`), `rows = batch.rows() =
   8*bs` => **1 unordered merge per `dspine2_draft_batch` call**, executed before the
   `eff_max_count<=1` hybrid return (so even depth 1 reaches it).

### 3.5 Y20 fast-path predicate and fallback
`dspine2_merge_topk` calls the fast function only when
`!ordered && k_out > 64 && start != rows` (`dspine2.cpp:775-776`). Inside the fast
function, width eligibility is `k_per_rank <= cap(1024) && k_out <= 1024 && k_out <
3*k_per_rank` (`dspine2.cpp:628-630`). It returns the first row with an exceptional
input (`id >> 31`, exponent all ones, or subnormal `exp==0 && mant!=0`,
`dspine2.cpp:673-674,684`); the generic loop then handles that row and calls
`merge_run(r+1)` again (`dspine2.cpp:846`), allowing fast->generic->fast transitions.
Top-k local kernel rejects nonfinite logits (`runtime_ops.hip:4105`) and pads
`UINT32_MAX/-INFINITY` only when `n_local < k` (`runtime_ops.hip:4094,4130-4131`).

### 3.6 Actual gather bytes (source formulas)
For a merge with `n = rows*k`, `per_rank_bytes = n*(4+4) = n*8`
(`dspine2.cpp:37-38`, `collectives.cpp:720-733`). Each rank sends `per_rank_bytes` to
both peers and receives `per_rank_bytes` from both (`rdma_fabric.cpp:4632,4812,4927`,
`halomesh_transport.h` world=3, links=2):
- per-rank gather payload = `per_rank_bytes`; buffer = `3*per_rank_bytes`;
- unique fabric wire bytes = `6*per_rank_bytes`; per-rank tx = `2*per_rank_bytes`,
  rx = `2*per_rank_bytes`;
- D2H before merge = `per_rank_bytes`; host copies in the allgather path =
  `8*per_rank_bytes` (local memcpy, exchange memmove, tx memcpy, 2 peer rx copies,
  post-gather rank_ids/rank_vals copy); output arrays = `per_rank_bytes`.
`allgather_equal_bytes` checks `3*per_rank_bytes <= 80 MiB` (`collectives.cpp:723`);
`dspine2_allgather_topk` checks `n <= kDspine2MaxP1 = 131072` (`dspine2.cpp:39`).

## 4. Call table (expected vs observed)

Observed in `results.txt` SECTION 2 and SECTION 6. Representative per-call bytes:

| kind | bs | rows | k | path | gather/rank B | buffer 3x B | wire unique B | D2H B |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| unordered pass1 | 1 | 8 | 1024 | Y20_fast_all_rows | 65,536 | 196,608 | 393,216 | 65,536 |
| unordered pass1 | 2 | 16 | 1024 | Y20_fast_all_rows | 131,072 | 393,216 | 786,432 | 131,072 |
| unordered pass1 | 4 | 32 | 1024 | Y20_fast_all_rows | 262,144 | 786,432 | 1,572,864 | 262,144 |
| unordered pass1 | 8 | 64 | 1024 | Y20_fast_all_rows | 524,288 | 1,572,864 | 3,145,728 | 524,288 |
| unordered pass1 | 16 | 128 | 1024 | Y20_fast_all_rows | 1,048,576 | 3,145,728 | 6,291,456 | 1,048,576 |
| ordered spine | 1 | 7 | 16 | generic_all(ordered=true) | 896 | 2,688 | 5,376 | 896 |
| ordered spine | 16 | 112 | 16 | generic_all(ordered=true) | 14,336 | 43,008 | 86,016 | 14,336 |

Per `dspine2_draft_batch` call totals (2 ordered + 1 unordered): `gather/rank =
67,328*bs`, `buffer = 201,984*bs`, `wire unique = 403,968*bs`, `D2H = 67,328*bs`,
`host_copy = 538,624*bs`. Maximum `bs=16`: `gather/rank=1,077,248`,
`buffer=3,231,744`, `wire unique=6,463,488`, `D2H=1,077,248`, `host_copy=8,617,984`.

Planner scenarios (`results.txt` SECTION 3):
- Default runtime + H `spec_enabled=1`: S=1 -> depth 8, 1 call `bs=1` (pass1 rows 8,
  ordered rows 7); S=2 -> depth 2, `bs=2` (16/14); S=4/S=8 -> depth 0 (adaptive
  `spec_max_active=3`), **no DSpine2 call**. S=2 backoff probe -> depth 1, `bs=2`.
- Nonadaptive (`HALOMESH_BATCH_SPEC_ADAPTIVE=0`): S=1/2/4/8 -> depth 8, `bs=S`.
- `spec_max_active=8, spec_multi_k=3`: S=4/S=8 -> depth 3, `bs=4/8`.
- `spec_multi_k=0`: S>=2 -> depth 0, no call; S=1 still depth 8.
- `suffix_limit=0` vs `128`: identical shapes/bytes; phase moves from
  `propose_batch@forward_execute_end` to `resolve_drafts@forward_execute_start`.
- Mixed temperature: splits into two calls (e.g., S=4 -> `bs=2+2`), doubles ordered
  merges (4 vs 2) and unordered merges (2 vs 1); total gather bytes stay linear in total
  participating `bs` (269,312 for 4 sessions).
- Unequal depths (grid `0;1;2;3`): depth-0 sessions are excluded; S=4 -> `bs=3`,
  S=8 -> `bs=6`. Per-session depth 1..8 does not change `rows` (always 8 per slot).
- External seed / ngram suffix_hit: excluded from DSpine2 (e.g., seeded S=4 with depths
  `0;2;3;1` -> `bs=3`; suffix_hit second session -> `bs=2`).
- DFly loaded or neither drafter: no DSpine2 call.
- H default `spec_enabled=false`: no DSpine2 call.

Input-class transitions (`results.txt` SECTION 3):
- Normal finite: unordered pass1 `fast_rows=rows`, `generic_rows=0`.
- Subnormal/high-id/nonfinite at mid row (S=1, bs=1, rows=8): `fast_rows=7`,
  `generic_rows=8` (7 ordered generic + 1 unordered generic), 1 fast->generic and 1
  generic->fast transition; path `Y20_fast_with_generic_fallback`.
- Sentinel padding on all rows (`head_rows < 1024` class): unordered path
  `generic_all(all_rows_exceptional)` with 0 fast rows, 8 fast invocations returning
  row index; ordered already generic. Production head width is model-index dependent,
  so both classes are reported; no default is guessed.
- Ordered spine always generic regardless of input class.

Requested grid (`results.txt` SECTION 4): S=1/2/4/8 x uniform depth 0/1/2/3 plus unequal
ascending/descending levels x greedy/sampled/mixed temperature, using source-legal
`adaptive=0` so depths 0..3 are attainable. 72 rows; every row emitted with
`attainable=1`. Temperature grouping changes call count (`bs` sum unchanged); top_k
0/40/129280 does not change merge calls (`results.txt` SECTION 5 `GROUPING_CONTROLS`).
Graph controls (`hip_graphs`, `cp_graph`, `mr_ffn`, `dspine2_batch_save`,
`min_cum_prob`, `rdma_zero_copy`) leave the merge signature invariant
(`GRAPH_MODE_INVARIANT` rows).

## 5. Negative controls, edge cases and red-flag scan

- **24/24 illegal synthetic shapes rejected** (program exits nonzero if any accepted):
  sessions 0/257; depth -1/9; depth 3 under default S=2 (`spec_multi_k=2`);
  `k_per_rank=1025`; `k_out=1025`; `k_out=3*k_per_rank` (boundary predicate);
  zero k; rows=0; unordered rows=7; narrow `k_out=128, rows=8`; ordered `k=1024,rows=8`;
  ordered `rows=8,k=16`; `cp_graph=1` with `hip_graphs=0`; both DSpine2+DFly loaded;
  `spec_multi_k=9`; `dspine2_k=9`; temperature 2.5; top_k 129281; top_p=0;
  suffix_limit=513; learned depth on seeded/suffix_hit session.
- **Y12 archive check**: `summary.csv` has 612 data rows, 3 trial files, 3 arms
  (`full/direct/y12`), 2 clocks, 34 strata per trial (102 file-strata); `source.sha256`
  base hash matches V and candidate hash differs from Y20. Y12 is not Y20 timing.
- **integrity red-flag scan** (`ml_redflag_scan.py --files d220.cpp run.sh PLAN.md`):
  4 CHECK hits, 0 HIGH. All 4 are `NAN_MASK` checks on extracted source predicate
  strings / input validation (`dsp_topk_isfinite`, `dspine2_min_cum_prob`, temperature,
  top_p) — **Justified**: source-required validation; no rows are silently dropped.

## 6. Cost, uncertainty and gaps

- No hardware/RDMA/GPU measurement; bytes are exact integer source formulas, not
  elapsed time. `~0.35ms` is not measured here; P7/A owns timing.
- `head_rows` and `core_local_rows` are model-index inputs, not constants. Sentinel
  padding occurs only when `n_local < k`; both branches are represented.
- Runtime `dspine2_min_cum_prob` can shrink sampled `target_k` after pass 1 and hybrid
  suffix extend can grow drafts, but neither changes the pass-1 merge shape (`rows=8*bs`,
  `k=1024`) nor the ordered spine shape.
- `dspine2_draft_batch` can also call `dspine2_hybrid_suffix_extend` (suffix extension)
  and tail scoring after pass 1; those do not call `dspine2_merge_topk` in production.
- D179 `inputs.sha256` is missing, so d179's own input pin could not be re-verified;
  d179 delivered manifest verified.

## 7. Integration and named next test for coordinator A

- **Integration**: A/P7 should use the reachable shapes in SECTION 6: unordered pass-1
  `k_per_rank=k_out=1024, rows=8*bs` (`bs=1,2,4,8,16`; rows 8/16/32/64/128) and ordered
  spine `k=16, rows=7*bs` (`7/14/28/56/112`, generic only). Narrow `k_out` and ordered
  fast path must be rejected as unreachable.
- **Named next test**: host-only exact A/B timing of pinned V vs Y20
  `dspine2_merge_topk` on production shapes (`rows=8*bs`, `k_per_rank=k_out=1024`,
  `ordered=false`; and ordered `k=16, rows=7*bs`) with normal, tie/signed-zero,
  subnormal, sentinel-padded, high-id and nonfinite rows, reporting only merge+host
  gather scope; if the claimed ~0.35ms requires narrow widths or ordered fast path,
  close it as unreachable. Then P7 full-step timing with native weights and exact parity.
