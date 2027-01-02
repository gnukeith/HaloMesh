# d160 report — split-prefill launch-failure, stale-index, predicate and dead-code revision

## Decision and input revision

**Return for paired re-review after integration; correctness revision only, no
deployment or speed claim.** Production-only incremental patch `d160.patch`
against pinned mc6 candidate:

- `manifest.sha256` = `8654ac417e2734673d99449ddd86a4fb74b50e62c8f70e6202d4d01b3c983295`
- `candidate.patch` = `6e2817f79c140947410aae2fc3e92980b188061210267bb2586253bc882825a1`
- `d160.patch` = `071448651b701cdb8bc6b2d488f36d3f755ee9b33df677e9309890ecdc9cc224`

References read: pinned mc6 manifest/patch/candidate sources, `compare-v1/a137`
(return for revision), `compare-v1/d154` (pass with test/cleanup follow-ups),
[Local workflow details omitted.]
paired independent review under `review policy` is still required.

Changed production files (only these three; `halomesh_kernels.h`,
`halomesh_kernels_internal.h`, `hip/attention*`, `hip/pages.hpp`, tests and
CMake untouched):

- `runtime/src/runtime_internal.hpp`
- `runtime/src/forward.cpp`
- `runtime/src/runtime_ops.hip`

## Findings addressed

1. **Missing immediate launch failures (a137 finding 1).**
   - `attention_kv_build_split` and `split_kv_indices` now return
     `hm_engine_status_t` (declaration and definition updated together).
   - Each rejects impossible zero work before launch with
     `HM_ENGINE_E_INVALID`: zero `win_span+dense+overflow` grid and
     `!batch.rows || !batch.stride`.
   - Each returns `HM_ENGINE_OK` / `HM_ENGINE_E_HIP` immediately from
     `hipGetLastError() == hipSuccess`, matching `decode_kv_prep_m1`,
     `attention_kv_build_direct` and `ring_update_and_shared_indices`.
   - The host sequence is now `hmrt::ops::SplitKvRun::run()`: build status is
     checked before any remap; every remap status is checked before any
     attention launch; attention status returns immediately. No added fence,
     sync, stream or allocation.
   - Pre-existing void wrappers (`attention_kv_build_batch`,
     `attention_kv_build`, `shared_kv_indices`) remain unchanged; a137 scoped
     the new patch's "two new launch boundaries" to the split build and remap.
     This is a residual pre-existing path, not a split regression.

2. **Stale indices (a137 finding 1).**
   - Every chunk's remap is staged into a disjoint slice of `e.attn_idx_batch`
     at cumulative element offset `sum(rows*stride)`. Capacity proof: the plan
     gate bounds `count <= kAttnBatchRows`, `LongKvBatch::stride <=
     kWindow+kIndexTopK`, so stages use `<= count*(kWindow+kIndexTopK) <=
     4096*640` int32 = `kAttnIdxBatchBytes` exactly.
   - Remap stage 0..N-1 and their immediate status checks complete before the
     first attention launch, so a failed build or failed first/later remap
     launches **zero** attention consumers. A stale in-range value (e.g., 768)
     left in `attn_idx_batch` cannot be read by a consumer. Attention per-chunk
     launch failure stops all subsequent chunks.
   - The fixture prefills all index slots with stale 768, then verifies every
     consumed index against fresh `split_kv_index` output; it also injects
     build failure, first/middle/last remap failure and attention failure.

3. **Distributed root exclusion (a137 finding 3).**
   - Replaced `split_request.distributed = e.owner != nullptr` (lane B pointer)
     with the exact predicate `index_queries` uses at `forward.cpp:872-874`:
     `cr_u != 0 && dist_idx::eligible(e.dist_index, root.cfg.world_size,
     root.cfg.rank, cnt, (p0+cnt)/cr_u, layer > kCandidateLayer,
     graph || root.cp_capture(), is_prefill)`.
   - A root engine or ordinary TP rank whose run is routed through
     `index_queries_dist` is now rejected by `split_kv_plan`; a secondary lane
     with distributed scoring inactive is not spuriously excluded by `e.owner`.
   - Fixture checks: for p0=409600, cnt=1024, rank 0/1/2 and prefill=true,
     `dist_idx::eligible` is true and `split_kv_plan(..., distributed=true)` is
     rejected; the same shape with `distributed=false` plans `use=true`
     (overflow 42463, tail 43.66 MB). Compact/in-graph/non-prefill-short/
     disabled/world-size/rank/n_groups negative predicates also checked.

4. **Unused fields and unreachable guard (d154 finding 3).**
   - Removed `SplitKvPlan.batch_rows` and `.split_rows`; both are now local
     consts in `split_kv_plan`.
   - Removed constant-false `SplitKvRequest.graph` and `.multi` fields and
     their dead condition terms (the sole call site is already in the
     non-multi, non-graph branch). `split_kv_plan` now rejects
     `distributed || selected || !prefill || !scratch_aligned`.
   - Removed the unreachable `if (o >= overflow) return;` in
     `k_attn_kv_split_build`; `grid` is exactly `win_span + dense + overflow`,
     so launched tail rows satisfy `o < overflow`.
   - `scratch_aligned` remains a 4-byte check (exact requirement for the int32
     overflow map at `tmp_bf16 + overflow*kHeadDim`); workspace supplies 256-byte
     alignment. Not changed because it is live validation, not dead.

## ABI, validation, device path and lifetime preserved

- **ABI:** `include/halomesh_kernels.h` and `halomesh_kernels_internal.h` are
  byte-identical to pinned mc6; `hm_attention`, `hm_sparse_mla`,
  `hm_sparse_mla_split` symbols/signatures unchanged. Host ABI test passes.
- **Invalid operands:** `hm_sparse_mla` / `hm_sparse_mla_split` validation is
  unchanged (same short-circuit conjunction, same tree subtraction ordering,
  same split bank checks). Only the two new host wrappers gained zero-work
  rejection, matching existing `attention_kv_build_direct`.
- **Exact device path / arithmetic:** `attention<Split>`,
  `attention_heads<*,Split>`, `attention_prefill<Split>`, `attention_row`,
  `split_kv_index`, unpack/load math and all flags/offsets are untouched.
  Successful split runs issue the same bank build, same remap kernels and same
  attention kernel launches with the same descriptor fields; only host staging
  pointers for `attn_idx_batch` chunks differ (disjoint slices within the
  existing buffer). No weight precision, rounding, order or fallback changed.
- **Lifetime:** `kv_hi = tmp_bf16` at element 0; `idx_hi =
  tmp_bf16 + overflow*kHeadDim` uint16 elements, i.e. byte offset
  `overflow*1024`; tail bytes `overflow*(512*2+4)=overflow*1028 <=
  kTmpBf16Bytes` (max overflow 65280, bytes 67,107,840, 1024 B left; +1 rejects
  at 67,108,868). Build rewrites every window/dense/overflow row and map entry
  each participation; nothing writes `tmp_bf16` between build and the last
  attention launch; all remap stages complete before attention consumes any
  slice; `attn_idx_batch` capacity bounds staged chunks. No persistent scratch,
  no extra allocation, no added synchronization round.

## Hypothesis, rival and cost

- Chosen H1: immediate status returns + staged remaps make failure paths total
  (zero consumers after any preparation failure) without changing successful
  launches, device arithmetic, memory or synchronization.
- Rival R1 (sequential remap/attention loop with status checks) is a smaller
  diff but launches earlier consumers before discovering a later remap failure;
  it was rejected for the weaker failure property. Rival R2 (rename
  `distributed` to `secondary_lane`, allow distributed-root splitting) was not
  chosen because the assignment asks for distributed-root exclusion.
- Overhead: one status check per split build/remap, one extra host loop over at
  most 64 chunks (cheap), and staged index writes use the same total bytes
  written/read by remap/attention as before, spread across `count*stride`
  instead of reusing the first chunk slice; possible L2 temporal-locality change
  is unmeasured. No extra launch, sync, allocation or persistent RAM.
- Speed condition (not tested): whole-task 3x requires
  `f(1 - 1/s) - h >= 2/3` for exposed phase fraction `f`, phase speedup `s`,
  normalized added cost `h` under fixed overlap. For comparison baseline per
  step `b` and candidate `c`, whole-step ratio `r` gives `c/(b*r)` including
  misses. No measured `f`, `s`, `h`, `b`, `c` or `r` here; no speed claim.
  Earlier mc6 L1 counts (p0=409600, cnt=4096: 2,109,376 -> 209,023 rows,
  10.09x, +1 launch/layer) remain unmeasured on gfx1151.

## Verification (L2 simulation / L3 host only)

All commands run on assigned core 2 with `ulimit -c 0 -f 16384 -v 450560`,
`TMPDIR=work/d160`, serialized by exclusive `flock` on
`.../cycle/limits/2` plus `taskset -c 2`. No HIP build, Cargo, hardware,
network, service, agents or checkout edits.

1. **CPU fault fixture — PASS**
   - Command: `cd work/d160 && ./run.sh` (log `run.log`).
   - Compiles `fault_fixture.cpp` against `work/d160/candidate` headers with
     host `g++ -std=c++20 -O2 -DNDEBUG -D__HIP_PLATFORM_AMD__ -Wall -Wextra
     -Werror -fno-fast-math -ffp-contract=off`.
   - Result: `RESULT checks=1321589 fails=0 PASS`, `positive_run_rc=0`.
   - Max RSS 197,516 KiB, elapsed 0.06 s (`rss.log`).
   - Executes actual production `hmrt::ops::SplitKvRun::run()` (the function
     called by `forward.cpp`), actual `split_kv_plan`, `split_kv_layout`,
     `split_kv_index`, `LongKvBatch`, `hm::attention_index` and
     `hm::attention_row<true>`; mocks launch-boundary functions field-for-field
     and inject faults.
   - Covers: exact 2x plan boundary (p0=327416, cnt=640; layout 767/163233/795,
     split=164000, slots=164795; cnt=639 rejected by gain); max tail 65280/+1;
     all plan gate rejects; distributed-root eligibility/root exclusion; success
     in two generations with stale 768 index poisoning; all rows/map entries
     rewritten; `idx_hi` exact offset and guard words untouched; build failure
     (E_HIP and E_INVALID) with zero remap/consumer and untouched scratch;
     first/middle/last remap failure with zero attention consumers and exact
     status; attention failure stopping later chunks; no mock call after error;
     invalid `SplitKvRun` guards.
2. **Negative control — CAUGHT**
   - `run.sh` copies the patched candidate tree to a temporary directory,
     removes the remap status check in `runtime_internal.hpp`, recompiles the
     same fixture, runs it, and requires nonzero exit with `FAIL`.
   - Result: `negative_compile_rc=0`, `negative_run_rc=1 (expected nonzero)`,
     `NEGATIVE_CONTROL_CAUGHT`; mutant output shows stale index consumed and
     remap/consumer assertions failing. Temp copy removed on exit.
3. **Host syntax check of modified `forward.cpp` — PASS**
   - `g++ -std=c++20 -O0 -fsyntax-only -DNDEBUG -D__HIP_PLATFORM_AMD__
     -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` with candidate
     include dirs: `forward_syntax_rc=0` (`syntax_forward.log`, empty).
4. **Patch replay — PASS**
   - Applied `d160.patch` with `patch -s -f -p1 -F0` to a private copy of pinned
     mc6 candidate; `diff -qr` against `work/d160/candidate` is byte-exact
     (`forward_patch_rc=0`, `forward replay exact`, `replay.log`).
   - `diff -qr` pinned vs candidate lists only the three production files.
5. **Untouched baseline host tests — PASS**
   - `tests/abi.c` compile/run rc=0; `tests/test_pages.cpp` compile/run rc=0
     (`host_baseline_tests.log`).
   - No test-tree or CMake edits (separate owner).

Fixture-side initial negative result: first fixture run had two wrong test
assertions (checked `overflow+1` cap on a non-max shape, and assumed
`is_prefill=false` always ineligible when 1024 rows meets decode `min_rows=3`);
both were corrected to test the intended bounds (`max_overflow=65280/+1` and
decode count 2) before the passing run. No production failure occurred.

## Not verified / limitations

- No HIP compilation, device execution, generated-code/register/occupancy
  inspection, native parity, TTFT/prefill timing or resource check (prohibited
  in this role). The `.hip` wrapper bodies and kernel guard deletion are
  statically reviewed only; `runtime_ops.hip` cannot be parsed by host `g++`.
- Fixture launch boundaries are field-for-field CPU mocks, not real HIP
  enqueues; real `hipGetLastError` failure semantics rely on the established
  pattern used by neighboring wrappers.
- `forward.cpp`'s construction of `SplitKvRun` fields is compiled by host syntax
  check and reviewed, but the fixture directly populates the equivalent
  production struct; only `SplitKvRun::run()` is executed end-to-end.
- No claim of identical first-fault chronology on invalid latent data (a137
  already documented that distinction) and no new performance claim.

## Handoff C (integration and recompilation)

1. Apply to a private copy of pinned mc6 candidate:
   `patch -p1 -F0 < work/d160/d160.patch` (or use `work/d160/candidate`).
2. Recompile/replace host and device objects for changed production files:
   `runtime/src/forward.cpp`, `runtime/src/runtime_ops.hip`, and any translation
   unit depending on `runtime/src/runtime_internal.hpp` (header declarations and
   inline `SplitKvRun` changed). Rebuild the runtime and matching kernel archive
   with the existing build configuration; no ABI header changed, so old
   prebuilt callers remain byte-compatible, but the kernel/runtime archive must
   be rebuilt together for the new wrapper return types and device guard body.
   Keep `halomesh_kernels.h`/internal header and attention device paths
   unchanged. Do not change tests or CMake in this handoff; separate test owner
   adds repository regression tests/registration (suggested from d154/a137:
   split-plan boundaries, index/sentinel/row boundary, fault paths).
3. Integration verification: run the bundled CPU fixture command above against
   the integrated tree, add the repository tests, build host/device components
   on the dev build machine (never compute nodes), then request the mandatory
[Local workflow details omitted.]
4. Before any cluster use, separately gated matched-device comparison must check
   exact native greedy/sampled parity and errors, guard active, whole successful
   task TTFT/cold prefill/decode/rolling delivery/p99/continuation and memory,
   including failed launch injection and old callers. Retain base until
   qualified; fallback is the existing untouched per-batch route (no silent
   fallback added). Rollback is reverting this three-file patch; no persistent
   state or migration exists.

## Artifacts and checksums

See `manifest.sha256` in this directory for SHA256 of `PLAN.md`, `d160.patch`,
`fault_fixture.cpp`, `run.sh`, `run.log`, `rss.log`, logs, this report, and
`candidate` changed files. Reproducible command: `cd work/d160 && ./run.sh`.
