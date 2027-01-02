# LDU-REV-CANDC7B: Independent Pre-Deploy Review (Reviewer B)

Target: Track 1 `cand-c-v7b` (`LH-DEC33`: A22b row-keyed multi-shape `MrFfnTable` + `runs in 2..8` + `HALOMESH_DECODE_TELEMETRY=1`)
Locked dir: `/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v7b-cross/`
Review branch/dir: `/workspace/HaloMesh` (CPU 8 only, no hipcc/GPU/ssh)

## Verdict

**APPROVE** for drained 3-node Stage 5 A/B (`HALOMESH_MULTIRUN_FFN_GRAPHS=1` vs `2`, paired with `halomesh-control-plane-cand-c-v3d`).

No blocking defects found. Row-keyed keys are complete for the captured FFN graph, failures fail closed, mode 1 is a true v7 control, and mode 0 allocates nothing. Non-blocking notes are in "Edge cases / nits" below.

## What this change does

- Adds `MrFfnMode` (`Off=0`, `Legacy=1`, `RowKeyed=2`) with a strict env parser for `HALOMESH_MULTIRUN_FFN_GRAPHS`.
- Mode 2 keys FFN graphs by `(epoch, layer, slot, tx, normalized, buffer_b, tier1, u2, mapped, rows)` instead of `(counts_, verify_)`; `MrFfnTable` grows to `slots*40*max_shapes` cells (default 24, lazily indexed by `shape_index_[rows]`); `runs` accepts 2..8 (up from `{2,4,8}`).
- Mode 1 keeps the exact v7 `{2,4,8}` + full `counts_`/`verify_` key and 1 cell per `(slot, layer)`.
- Adds opt-in `HALOMESH_DECODE_TELEMETRY=0|1` stderr counter line (`[halomesh-telem] ...`) every 256 successful steps and on clean teardown, before `destroy_all`.
- `multirun_ffn_graphs` widened to `uint32_t` and hashed into `fabric_readiness_signature`; `decode_telemetry` is not hashed (local output only).

## 1. Integrity, modes, patch algebra, ABI

| Check | Result |
|---|---|
| `artifacts.sha256` in locked dir | **5/5 OK** |
| Pinned hashes START == END | **PASS** (all 5) |
| Modes | **0555** both `.so`; **0644** both patches + test |
| `sources.sha256` (`sha256sum -c --quiet`) | **PASS**, 458 files |
| Patch algebra | **PASS**: `db0143ab + v7 overlay + delta` == `db0143ab + v7b overlay` == `cross/src` (458/458 files, zero diffs, zero extras) |
| Reverse apply checks | **PASS** delta and v7b overlay |
| Delta scope | **5 files only**: `engine.cpp`, `forward.cpp`, `multirun_ffn_graph.hpp`, `runtime_internal.hpp`, `test_runtime.cpp` (+215/-28) |
| Untouched dirs vs v7 | **IDENTICAL**: `control-plane/`, `kernels/hip/`, `kernels/include/`, `kernels/transport/` |
| `kernel/libhalomesh_kernels.so` | **byte-identical** to `cand-c-v7` (`cmp`) |
| `runtime.map` | **identical** to v7 |
| `nm -D` runtime exports | **22/22 defined names+types identical**; full 300/300 `nm -D` type+name multiset identical (hashes equal); only intra-.so addresses shifted |

END hash readback:
- `runtime/libhalomesh_runtime.so`: `a782e902bf0777b7cba8de0905e8abfaf8f072dddd8aa40188b990d734a843fe`
- `kernel/libhalomesh_kernels.so`: `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606`
- `cand_c_v7b_delta_vs_cand_c_v7.patch`: `2c1c3dd10be49d91478e9289720f73b04a25787e5390da3b65a8af15c49b09bb`
- `cand_c_v7b_overlay_vs_b8.patch`: `db1438d6c749398cc32c3a34e46be6ba90c7e3d62afb8b749d13a8ae1278ec67`
- `test_a22b_multishape.cpp`: `d8f4ee3b31abb82a4cb2ca988a60fb0ee82e462be44fe39a679c6df693ffd6eb`

## 2. Code audit

### 2.1 `do_ffn` + `run_mr_ffn_stage` zero hidden dependence on `runs` / `counts_` / `seqslot` / `verify_`

Read in v7b source (`forward.cpp:108-115, 1435-1566, 1615-1752, 1774-1943, 2033-2157`; `collectives.cpp:403-466`; `runtime_ops.hip:232-300, 4928-4990, 5094-5100`; `runtime_internal.hpp:1851-1904`):

- Preconditions: `stage_mr_ffn` requires `ffn && admitted && !cp_capture && base==0 && batch.start==0 && n==batch.count==rows`; `target_stage` also asserts `source.original==n && source.offset==0`. `prompt_shape` for kind-0 slots gives fallback `{n,0}` (`prompt_block` returns `{}` for `slot.kind != 1`), so `slice={n,0}` independent of prefix/pos/counts.
- `check_mr_ffn_batch` (mode RowKeyed) rejects: CP/pipe/YOCO/dual/ordered, invalid plan, image/any nonzero row kind, spec replay, non-replicated, un-compiled tier1, `grouped_min!=65`, `runs!=slots`, runs outside 2..8, non-contiguous base/offset/live/original, rows outside 2..64, kind!=0, deferred/has_capture/pos mismatch, prefix, bad seqslot, duplicate slot/seq, non-zero row count constraints. That fixes every input the closure reads.
- Closure inputs and branch selectors:
  - `hc_proj_sinkhorn` (when `tier1 && n<=16`): `cur`, `L.hc_ffn_fn`, scales, `e.hc_mix`/`mix`, `hc_partial`, `hc_counters`, template `R=n`. Fixed by key (`layer`, `buffer_b`, `tier1`, `rows`).
  - `project_hc` + `hm_mhc_sinkhorn_fp32`: `cur`, `original=n`, `rows=n`, `fn`; `original<=8/64` branches depend on `n` only.
  - `normalize()`: skipped iff `batch.normalized` (in key); otherwise `hc_pre_rmsnorm<<<n,256>>>` with `x_norm`, `pre=hc_attn24`, `L.ffn_norm`, `n`.
  - Router GEMM: `linear_bf16_to_f32(..., x_norm, L.gate_w, rows=n, logits, original=n)`; `launch==rows` because `ProjectionSlice{n,0}` and `original<=16` BF16 branch returns `live`; BF16 GEMM/GEMV selected by `n==1` only (MR n>=2).
  - `partial = reduction.dest(e.moe_f32)` = `mapped ? slot.tx : e.moe_f32`; `mapped_`, `slot_`, `tx_` all in key.
  - `slice.original >= grouped_min` false (`n<=64 < 65`); `n_image_rows==0`; `fused_dedup` depends only `(tier1, u2, n<=16)`; `fused_m1` false (`n>=2`).
  - Unfused `ops::moe_route` reads `row_kind_dev + base(0)` rows `0..n-1`, all zero because `b.any_nonzero_row_kind==false` and kinds `0`; kernel drops `r>=rows` warps before loads (`runtime_ops.hip:1505`).
  - `md`/`p` structs and every launch pointer/grid are functions of `(r0, n, layer, base=0)` and fixed scratch pointers; `slice.tile(r0,kDedupChunkRows)` uses only `(n,0,r0)`.
  - `reserved != nullptr` returns before `reduction.finish`; `finish` runs outside graph in `target_stage`.
- Therefore captured kernel sequence and pointers depend only on key fields; `counts_`, `verify_`, `seqslot`, `run.pos`, `run.row` cannot alter it. In mode 2 `make_mr_ffn_key_from_rows` deliberately zeroes `verify_`/`counts_`; mode 1 uses the old counts/verify key and legacy table.

### 2.2 Table state machine / edge cases

- `shape_index_[65]` (`int8_t`, fill `-1`): `key_matches_table` requires row-keyed `2 <= rows < 65`, so index is always 2..64; `max_shapes_` capped at 24 at ctor and `static_assert <=32`/`<=127`; `shape_count_` cast safe (0..23). `cell_for` index `((slot*40+layer)*max_shapes)+shape_slot`, bounded by `idx<cells_.size()`.
- `warm_after_fence`: allocates shape slot only if free, only after fence; new slot's cells are empty by construction. At cap, returns false (no eviction). Re-warm after abort/replay failure reuses existing `shape_index_` entry cleanly.
- `lookup`: unseen shape -> `MissCold` if below cap else `MissConflict`; allocated shape -> `Empty` -> `MissCold`; `Capturing` -> `Invalid`; `key==k` -> `Capture`/`Hit`; `same_shape_except_tx` -> `TxMismatch`; other flag/rows mismatch -> `MissConflict`. `TxMismatch`/`Invalid` are protocol errors in `run_mr_ffn_stage`; `MissConflict`/`Disabled` eager-launch and record no warm.
- `publish_capture`: requires `cell_for(k)` valid + `Capturing` + `key==k`; idempotency fails closed. `abort_capture`/`record_replay_failure`: clear cell key/state, decrement `exec_count_` only when `Ready`, keep shape slot allocated, disable admission if destroy fails.
- `destroy_all`: clears all key/state, `exec_count_=0`, `shape_index_.fill(-1)`, `shape_count_=0`, disables admission; callers (`workspace_free`, `invalidate_after_fence`) run after stream fence.
- `invalidate_after_fence`: `destroy_all` first; requires `next.gen > epoch_.gen`, same slots, valid slots; updates epoch and re-enables only on success. `engine.cpp:2122-2148` only calls it when purge/revoke can quiesce GPU, uses `mr_ffn_epoch+1`, disables admission on any local status error.

### 2.3 Mode 0 / Mode 1 / 2 and telemetry specifics

- Mode 0: parser unset/`0` -> 0; no `MrFfnTable` allocated (`engine.cpp:1223`); `build_mr_ffn_batch.multirun_ffn_graphs=false`; `target_layers` skips `mr_ffn_graphs` null. No graph memory, no telemetry I/O.
- Mode 1: Legacy key exact v7 fields + table 1 shape; `check_mr_ffn_batch` runs still `{2,4,8}`. A/B control is genuine.
- Mode 2: runs 2..8, rows 2..64, 24 shapes per epoch; 25th shape deterministic eager fallback until purge epoch (intentional, no eviction).
- `fabric_readiness_signature`: hashes `uint32_t(multirun_ffn_graphs)`, so rank mode mismatch 1 vs 2 changes signature and fails readiness barrier (`HM_ENGINE_E_PROTOCOL`); 0/1/2 all distinct. `decode_telemetry` not in signature (local-only). Test `runtime_options` + `test_switches` strict parser checks passed.
- Telemetry: `emit_mr_ffn_telemetry` prints only fixed labels and numeric counters (`steps`, `mr_ffn_mode`, `hits`, `captures`, `miss_cold/conflict/inelig/grouped`, `shapes`, `execs`). Zero PII/paths/hostnames/ranks.
  - Called in `run_step` (`engine.cpp:1965-1966`) and `run_worker` (`2336-2337`) after step/snapshot publish, outside any graph capture; and in `workspace_free` (`543`) before `destroy_all`.
  - When flag 0: only `++step_counter` and `& 256` + bool test per step; no `fprintf`, no `distinct_shapes` vector, no syscall. When 1: one short stderr write per 256 steps (rank 0 `run_step` holds `step_mu`+`fabric_mu` briefly; worker unlocked).
  - Legacy `distinct_shapes()` scans cells vector only on telemetry/shutdown; RowKeyed O(1) `shape_count_`.

### 2.4 Edge cases / nits (non-blocking)

1. `invalidate_after_fence` can set `enabled_=true` on a table whose ctor returned early with `cells_.empty()` (for example `MrFfnEpoch{0, valid_slots}` table then purge). Production `engine_connect_fabric` rejects `!enabled()` before any purge, so unreachable in service; a test-only direct misuse would then see `MissCold` forever (warm fails, next lookup `Invalid`). Optional hardening: require `mode_ != Off && !cells_.empty()` before re-enable.
2. `workspace_free` early returns on wedged/unsynced teardown skip the final telemetry line (periodic 256-step lines still present). Acceptable.
3. Telemetry summary omits `miss_disabled`, `proto_tx_mismatch`, `capture_failures`, `replay_failures`, `purges` (those cause step error/fatal anyway). Optional future print.
4. Shape cap: 25th distinct `rows` in one epoch stays eager (`MissConflict`) until purge/revoke bumps epoch; correct fail-closed fallback, worth knowing during A/B interpretation (`miss_conflict` jumps if workload has >24 distinct row totals per slot epoch).
5. RowKeyed `shapes` telemetry is epoch allocation count (`shape_count_`), so abort/replay failure keeps it counted; `execs` is live Ready graphs.

## 3. Fresh verification runs (CPU 8, /tmp copies)

| Check | Command / config | Result |
|---|---|---|
| ISA audit | `PATH=/usr/lib64/rocm/llvm/bin:$PATH python3 audit_isa.py gfx1151 -v libhalomesh_runtime.so` on `/tmp/rev-candc7b-sec` copy | **1065 kernels, 7 images, wave32, zero spills/scratch/FP64**, wmma 2104, ds_bpermute 5028, bfi 2375 |
| Multishape unit test GCC | `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` | **9577 checks, 0 failures** |
| Multishape test Clang O1 + ASan/UBSan/LSan | `clang++ -O1 -g ... -fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` | **9577 checks, 0 failures** |
| Multishape test Clang O2 + ASan/UBSan/LSan | same at `-O2` | **9577 checks, 0 failures** |
| CTest | copied runtime to `/tmp`, redirected `CTestTestfile.cmake` paths, `ctest --output-on-failure` | **10/10 passed** (13.63 s), including `runtime_tests` with new parser checks |
| `perf_redflag_scan.py --base HEAD` | delta vs v7 in scratch git repo | **0 HIGH, 1 CHECK**: `LOGGING_IN_PATH` `engine.cpp:368` fprintf. **Justified**: opt-in telemetry only, off by default, outside capture, 1/256 steps + teardown. |
| `ml_redflag_scan.py --base HEAD` | same | **0 HIGH, 1 CHECK**: `EVAL_CODE_TOUCHED` `test_runtime.cpp`. **Justified**: moved `HALOMESH_MULTIRUN_FFN_GRAPHS` into stricter explicit parser block (`unset/0/1/2` + 10 bad strings) and added telemetry parser block; no weakened assertions. |
| `find_litter.py --base HEAD` | same | **0 candidates** |
| `strings -a` | runtime .so | `[halomesh-telem] ...`, `HALOMESH_DECODE_TELEMETRY`, `HALOMESH_MULTIRUN_FFN_GRAPHS` present in runtime + `runtime_tests`; grep for `/home`, `user`, emails, private IPs, secrets clean; no PII in delta patch/test/source scan |

Not run (containment): `hipcc` rebuild, GPU replay, live 3-node A/B. Binaries in locked dir carry the new strings/tests and `runtime_tests` passed.

## 4. Stage 5 A/B notes

- Use the same locked runtime + `halomesh-control-plane-cand-c-v3d`; set `HALOMESH_MULTIRUN_FFN_GRAPHS=1` vs `2` identically on all 3 ranks (different values intentionally fail readiness signature). Add `HALOMESH_DECODE_TELEMETRY=1` on rank 0 (or all; not hashed) to read `hits/captures/miss_*/shapes/execs`.
- Expected mode 2 signature: `shapes` rises above 1 as row totals/verify splits vary, `miss_conflict` low (not scaling with every step), `execs` grows lazily to shapes×slots×40 eventually, `miss_grouped` only for M>=65; mode 1 will show `miss_conflict` on first differing counts/verify/rows per slot/layer and `execs` pinned at <= slots×40×1.
- If `HALOMESH_CP_GRAPH=1` is set, runtime takes `CpProgram` branch and never creates `MrFfnTable` (mode 1 vs 2 becomes no-op). Keep CP graph env off for this A/B (default 0 in source; CP binary pairing is separate).

## 5. Cleanup

`/tmp/rev-candc7b-sec` removed; `TMP_ABSENT_OK`. No tracked repo files modified; report is the only new untracked file under `work/review-candc7b-sec/REPORT.md`. (Unrelated `/tmp/rev-candc7b-a` pre-existing from another reviewer left untouched.)
