# Blind C review — pinned/c17 (`7b1e4bd…`, patch `ea3b4c6…`)

[Local workflow details omitted.]
Inputs: `cycle/pinned/c17/{base,candidate,candidate.patch,manifest.sha256}` + `compare-v1/{brief.md,events.md}`, `cycle/{brief.md,frontier.md,review policy}`.
No source edits, no hardware/network/HIP builds. All compile/run under `flock -x limits/0 taskset -c 0`, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d159/tmp`.

## Disposition

**PASS / APPROVE c17 for the reviewed scope — no blocking defect found.**
One low hardening note (unreachable today), one CMake UX note, and the expected hardware-only residual (device `test_index_shared` + ROCm `hipMemcpy2DAsync` semantics not runnable in this CPU-only lane).

## 1. Exact closure / replay (ev/closure.log, ev/replay.log)

- `manifest.sha256` sha256 `7b1e4bd240f05d484386bc6e2067ff86631a82559aeef65817668967f81241ed`; `candidate.patch` `ea3b4c6751bd002ac569f11353a0f46ba7356e9b5656b7d1f137bd780a89e269`.
- `sha256sum -c manifest.sha256`: **259/259 OK**. Counts: base 126 + candidate 132 + candidate.patch 1 = 259. Only 6 added files: `runtime/src/fabric_preflight.hpp`, `runtime/tests/{CMakeLists.txt,test_dist_index_caller.cpp,test_dist_index_caller.py,test_fabric_preflight.cpp}`, `tests/test_index_shared.cpp`; 16 files changed.
- Forward replay: copy `base` → `patch -p1 candidate.patch` → `diff -r` against `candidate`: **identical**.
- Reverse replay: copy `candidate` → `patch -p1 -R -E candidate.patch` → `diff -r` against `base`: **identical**. (`-E` required only because the diff creates new files without `/dev/null`; without `-E` six zero-byte files remain.)
- Exact file hashes: candidate `dist_index.hpp` `cc9cd936…`, `forward.cpp` `3d70934e…`, `engine.cpp` `65f44d2a…`, `fabric_preflight.hpp` `8a03bbdf…`, `schedule.cpp` `269cc58c…`, `runtime_internal.hpp` `4df5d713…`, `hip/index.hip` `7298e52a…`, `CMakeLists.txt` `111f61da…`, `runtime/CMakeLists.txt` `2114900b…`.

## 2. Mechanism check (source-traced, candidate lines)

- **Call graph / yoco:** `target_stage` builds `yoco` once from broadcast `StepPlan`; passes `&yoco` through `do_attention_layer` → `index_queries` → `index_queries_dist` (solo, multi-run, dual lane). `late_dead(base+row,count)` is step-row local; `YocoPlan::p0` is run abs pos; matches production `index_queries` args. `kCompactIndexLayer` derived from `kIndexSources` → 24; static_assert + our 6.26M-check property test confirm `live(28/32/36) ⊆ live(24)` for all endpoints.
- **Live vs dead blocks:** `wire_blocks = candidates && !(yoco && !batch && yoco->late_dead(...))`. Live: full stride 2561 w/ tokens+blocks, 3 rounds @2048 rows; dead: 513 w/ tokens only, 1 round @2048, 2 rounds @8192 (owners 2731/2731/2730, chunk1 1028/1028/1027). `produce` 2D pitch `4*(1+T+(wire_blocks?B:0))`; token dst `frame+1`, block dst `frame+1+512`; last byte exactly `rows*sb`. Dead blocks locally validated from `cand_ids` sliced at `kBlockStageRows=426` rows (`426*2048=872448 ≤ kPeerSlotWords=872960`), folded into frame status `0x4` without changing `local=` log; peers validate their own owned rows and every rank sees status via allgather.
- **Shared table:** `index_queries_chunk` clears only when `!batch && !compact && slots==1 && kind==1`; per-row table copy skipped; kernel `locate(p.pages, Shared?0:row, …)` in both tile16_v2 and legacy; overlap check uses `table_stride * (Shared?1:m) *4`; `shared` rejects keys/candidate mask/candidate_ids/unaligned/none; null maxima rejected by `aligned()` (`p &&`). Runtime `restore_prefix` writes row0 and `ensure_pages` `store_u32` keeps row0 current; lanes share `page_table_dev`.
- **Pitches/masks/tokens/maxima:** selector consumes `tmp_f32` maxima (`blocks*5 <= tmp_f32_bytes` leaves mask after maxima); shared emits maxima at `(width+7)/8`; tokens ascending/pad validated on wire and locally; mask untouched in blocks-only; peer blocks stale only in dead rows proven unread this step (spec `dfly_shortlist` writes `cand_ids` before reading; no other reader).
- **Upload/error ordering:** round0 produce → sync (also retires previous call uploads) → validate → validate_chunk_frames → H2D peer uploads; c>0 build/produce/sync before reading peers and before rewriting `dist_idx_buf`; removed trailing `c+1<n` sync is covered by c>0 produce+sync on same stream. Every 2D/copy/sync/stage/allgather/pack failure returns protocol/HIP and sets `fabric_fatal` where GPU transport failed.
- **Protocol:** `fabric_preflight` preserves record `{0x484D5244, mode}` + legacy flag bits/rev7 and adds capability bit4; mixed old/new fails both directions; second handshake uses shared `kCmdReady`. `ex.length` stays 8; `peers_match` checks exact bytes/words.
- **CMake/dead code:** `HALOMESH_ACCELERATOR_TESTS` ON default registers/labels `index_shared`; OFF excludes only it with warning; `if(TEST index_shared)` works (cmake 4.3); `runtime/tests/CMakeLists` also configures standalone and via root/runtime subdirs; `test_fabric_preflight` added runtime CTest; old `fabric_preflight_mode`/local `kCmdReady` removed; no orphan symbols; all changed TUs host-syntax clean with `-Werror` (`forward.cpp, engine.cpp, schedule.cpp, collectives.cpp, test_runtime.cpp, test_index_shared.cpp`).

## 3. CPU evidence actually run

| Artifact | Command (with core 0 + flock) | Result |
|---|---|---|
| Candidate host gate | `ctest` standalone `runtime/tests`; then `python3 -B test_dist_index_caller.py CAND` | `1/1 Passed 3.31s`; `PASS caller shared=1 controls=10 independent faults=12`; 336500 KiB RSS, 3.29s wall; logs `caller_run.log`, `caller_time.log` |
| Candidate fence test | compile `test_fabric_preflight.cpp` `-O2 -Wall -Wextra -Werror`; run | `fabric_preflight: all controls passed` |
| Independent framing/validator | `src/indep_dist.cpp` (dist_index.hpp) | `INDEP_DIST PASS checks=274081` (24 row-counts × both modes: exact chunk spans/total, pack vs produce+stamp byte equality, all 3 ranks peers, status/token/block/length faults, empty slices, malformed plans, 8192 dead 2-chunk staging & 426 slices, block list adversarial, stamp bounds) |
| Independent yoco property | `src/indep_yoco.cpp` (schedule.cpp) | `INDEP_YOCO PASS cases=756 checks=6261639 begin24(69632)=67584` (random starts/cuts/prefix/emits/inactive + all 24..36 layer spans vs `late_dead`, outside rows, adversarial) |
| Independent dead 2-chunk caller | `src/dead8k.cpp` (real forward excerpt, R=8192, late_dead whole step) | `dead8k clean: rows=8192 owners=2731,2731,2730 chunks=2 prod=2 allgather=2 peer_uploads=4 tokens_all_exact blocks_own_only`; fault: chunk1 last block rejected `status=0x4`, `peer_uploads=2` (chunk1 untouched); `DEAD8K PASS` |
| Independent upload-error controls | `src/upload_err.cpp` (6 injected failures) | `2d-submit`, `sync-fence`, `dev-error-read`, `dead-stage-copy`, `peer-token-h2d`, `peer-block-h2d` all → `HM_ENGINE_E_HIP` + `fabric_fatal`; log `upload_err.log` |
| Negative controls (mutants of candidate copy) | `no_dead_fold` → `FAIL caller status or padding`; `no_stamp` → `FAIL caller local frame`; `always_wire_blocks` → `FAIL caller frame scatter`; `late_dead=false` → `FAIL caller frame scatter` | all 4 mutants rejected (`ev/mut_*.log`) |
| CMake gating | `cmake -S candidate` default/OFF; `-DHALOMESH_ACCELERATOR_TESTS=TRUE`; `cmake -S candidate/runtime` (`dummy_kernels.a`) | default 17 tests incl `index_shared`(accelerator)+`dist_index_caller`(host); OFF 16 tests, warning, no `index_shared`; `TRUE` → fatal `must be ON or OFF`; runtime 12 tests incl `fabric_preflight`+#12 `dist_index_caller`; summary `cmake_gating_summary.log` |
| Syntax/compile warnings | `g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror` on changed cpp + test_runtime; `-c test_index_shared.cpp` | rc 0, no warnings; object 120328 B |

Reproduce: `src/*.cpp` in `work/d159` with flags in logs; candidate inputs untouched.

## 4. Findings

- **[Low / optional hardening] `validate_block_list` overflow on unvalidated huge `len`** (`runtime/src/dist_index.hpp:232-236`): `n_blocks=(len+7u)/8u` wraps to 0 for `len>=0xFFFFFFF9`, then `blocks[std::min(kTopBlocks,0)-1]` = `blocks[UINT32_MAX]` OOB if list is all pad. **Not reachable today**: wire path rejects `len > kMaxContext` before call; dead path `lengths` derived from `pos < kMaxContext`/`cr`. Fix cheaply: reject `len > kMaxContext` or use `len/8u + (len%8u != 0)` and `if(!len) return validate_id_list(...)`. Non-blocking.
- **[Note] Strict CMake option regex** (`CMakeLists.txt:62`): `-DHALOMESH_ACCELERATOR_TESTS=TRUE/1` is fatal; only ON/OFF accepted. Matches the comment's explicit gate; document for packagers (we verified ON/OFF paths).
- **[Note / coverage] candidate caller trial is 2048-row fixed** (dead 1 chunk); my `dead8k` and `indep_dist` close the 2-chunk/8192-row dead path, and candidate `exercise_dead` already covers 2 staged slices on all ranks. Candidate `test_runtime` new yoco/helper tests are syntax-clean; full `runtime_tests` needs a HIP build to execute (not done per brief).
- **[Residual hardware-only, expected]** `test_index_shared` (device differential shared vs replicated + CPU oracle, 120-mask/guard/tail/NaN/ties/competition/blocks-only) and real ROCm `hipMemcpy2DAsync` D2D into coherent mapped `gather_buf` at pitch 2052/10244 are registered (`-DHALOMESH_ACCELERATOR_TESTS=ON`, fail-not-skip `require_device`) but not executable in this lane. Default runtime activates shared table for single-slot prefill (`yoco_skip=1`, `pingpong=1`); `HALOMESH_DIST_INDEX` default 0 is asserted by caller test (`nullptr`/`0`/`1`). Run both device CTest + one 3-rank live/dead prefill on gfx1151 before deploy; no silent fallback found.

## 5. Checksums (artifacts)

See `ev/checksums.sha256` (includes patch/manifest + `src/*` + all `ev/*.log`). Key:
`dead8k.cpp 1e646dfa…`, `indep_dist.cpp 1ec4768c…`, `indep_yoco.cpp 3dbfd119…`, `upload_err.cpp 1b9b31ee…`, `index_caller.inc 5144fda9…`.
