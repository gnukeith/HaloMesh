# d138 independent review — pinned c16

## Verdict

**PASS at pin for integration/code/formal CPU scope; 0 code blockers found. No approval/merge/deploy.** Device-only claim stays unproven here (no HIP build/device): run mandatory `index_shared` and `runtime_tests`/fabric parity on target; conditional notes below.

## Exact pin / scope

- `manifest.sha256` = `db47480b40bd40ed605598b6607fa2515b6880e61107ab00825537a322ff0e9f`
- `candidate.patch` = `f837ff90fd9a08432f183118ad5ef6e1a26ecd34c871ade238148c59add9dbd0` (also inside manifest)
- `sha256sum -c manifest.sha256`: 259/259 OK (126 `base/` + 132 `candidate/` + patch; manifest file set == base|candidate exactly).
- Replay: clean `base` + `patch -p1` == `candidate` (only our `apply.out` extra; exit1 from extra); `candidate` + `patch -p1 -R -E` == `base` exit0.
- Scope: 16 files, 6 added: `fabric_preflight.hpp`, runtime/tests CMake+caller cpp+py, `test_fabric_preflight.cpp`, `tests/test_index_shared.cpp`; 10 modified. No unrelated edits.

## What is integrated + challenges

- **Protocol compatibility (`fabric_preflight.hpp`, engine.cpp):** mode bit4 `kCapabilityDeadBlockElision` is disjoint from flags0..3 and rev7<<16; record stays 8 B `{0x484D5244, mode}`; length must be 8; old/new mixed rejects both directions (test_fabric_preflight all controls pass). Second readiness barrier still uses kCmdReady/signature, reached only after mode barrier. No duplicate old kCmdReady. Good.
- **Shared page entry (`hip/index.hip` + forward.cpp):** `Shared` threaded Rows4/8 legacy + Rows16 v2; only `locate(...,0,...)`; overlap table extent becomes `stride*1*4`; wrapper rejects keys/candidates/candidate_ids and null/misaligned maxima via launch/aligned; runtime route requires `!batch && !compact && slots==1 && kind==1`, so single-slot prefill same slot row0 map for every row; skips table_fill_rows; page descriptor points slot row0. Host caller test verifies descriptor values/tmp untouched/shared only layers2/20, non-shared 24; compile clean `-Werror`. CPU oracle in `test_index_shared` covers tiles 1..33, sources, tie/pin, invalid page/len, aliases row0/row>=1, scales, blocks-only, guard rows.
- **Mapped frame + stamp:** produce does 2D D2D tokens (+blocks only wire_blocks) directly at published stride; host stamps 0 status after fence; nonzero status uses pack_frame pad path (reads no IDs). `stamp_frame_status` matches pack_frame incl empty tail/overflow/short guard. Dead local chunk validates its blocks D2H in 426-row slices into second peer slot (426*2048=872448<=872960; cap dead1703=426+426+426+425), folds into frame status, keeps local= pristine. Peer uploads only tokens when !wire_blocks. Rounds/upload counts exact (dead1 round/2 uploads; full live 3 rounds/10,10,12). Removed end-round sync compensated by next round produce+sync / round0 raw_err sync; peer destinations and next local rows disjoint.
- **dead weirdness:** tests inject token/block/mask/stale/omit_token/omit_block; we also injected dead-list corruption and observed local frame status become protocol (mock `local frame` fails); helper sliced==full for boundary/rows. Valid-but-changed dead list only observed in dead rows; caller final exact block array catches.
- **YOCO late_dead:** derived `kCompactIndexLayer=24`, static asserts layer/cone containment; `late_dead` intersects [lo,hi) with [begin(24,E_i),E_i) for sorted endpoints. Beyond existing tests, randomized 3000 plans (1208 active; arbitrary start/prefix/cuts/emits/total future/past/zero, tail widened +64) matched union of non-kv spans for **all** compact sources row+range: PASS.
- **Exactness/state:** blocks dead non-owned left stale/poison (caller asserts owned written, peers not); no reader (24/28/32/36 skipped on dead spans; multi/batch/non-prefill/inactive yoco stays full frame); owned blocks generated/validated locally. Shared kernel same row0 values -> bit-identical math; device differential pending.
- **Privacy/minimalism:** no IDs/secrets logged; only synthetic tests; new helpers all used; old duplicate removed; syntax clean changed runtime sources (`-Wall -Wextra -Werror`) + test_index_shared host compile clean.
- **Registration/cross-build:** default root `HALOMESH_ACCELERATOR_TESTS=ON`; ON ctest includes index_shared(accelerator) + dist_index_caller(host); OFF warning excludes index_shared, still includes caller; TRUE rejected fatally; standalone runtime/tests CMake ctest passes. Host include root derived from HIPCC works here (`/usr/bin/hipcc` regular, `/usr/include/hip`). Minor portability caveat: symlinked `hipcc` (/usr/bin/hipcc -> /opt/rocm/...) would resolve `/usr/include` not real ROOT/include because DIRECTORY not REALPATH — fix only if build host symlinks hipcc.

## Conditional performance (L1/L2, no speed claim)

- Shared: removes one table-fill launch + `m*stride*4` writes per index chunk on solo prefill layers2/8/14/20.
- Dead layer20 R rows: frame 10244 -> 2052 B/row (4.993x), cap 341 ->1703; 2048 rows: 3 -> 1 allgather rounds, 20.98->4.20 MB frame payload; peer block uploads 0; 2 D2D copies replace D2H host staging+CPU pack plus 2-3 D2H block-validate syncs (426 slice).
- Exposure: only when layer20 target_stage call range all `late_dead`; 4096 prompt pingpong cut=2048 makes first half fully dead (50% layer20 rows: layer20 wire ~42->25.2 MB, lane0 1 round lane1 3); ordered tiles/prefix cuts widen; unsplit 4096 call spans cone=live -> no elision. Step formula `1/(1-f+f/s+h)`; h includes strided copy+sync slices; if layer20 f small, whole-step win incremental.

## Repro (core0 / flock / ulimit; logs in work/d138)

- `sha256sum -c manifest.sha256`; replay scripts in `replay/`, `reverse2/`.
- `./run_caller.sh` (taskset -c0, TMPDIR, PYTHONDONTWRITEBYTECODE, ulimit -c0 -f16384): `PASS caller shared=1 controls=10 independent faults=12` (12 fault lines).
- `./build_cpu.sh`: `fabric_preflight: all controls passed`.
- `./build_yoco.sh`: `yoco_boundaries_adverse_helpers: PASS`.
- `./build_prop.sh`: `yoco_random_property: PASS cases=3000 active=1208`.
- `cmake` ON/OFF/default + `ctest -N` (`cmake_candidate.out`), `./run_cmake_wrapper.sh` 1/1 pass, `./compile_index_shared.sh` host compile OK.
- `./syntax_changed.sh`: 6 runtime cpp clean.
- `./neg.sh` + `./run_neg45.sh` + `./run_deadfault.sh`: late_dead->caller `FAIL caller frame scatter`/yoco `late_dead(0,first+1)`; stamp->caller `FAIL caller local frame`/helper stamp eq; pin->helper pin check; shared off->caller compile fail (weak control); cap off->fabric cap check; dead corruption->`local frame` reject.
- Artifact checksums in `checksums.sha256`: `run_caller.sh 130227b0...`, `yoco_prop.cpp 4d0a0238...`, `test_yoco_new.cpp 54f4506e...`, `deadfault_test.cpp 3bd431a5...`, `caller_candidate.out 13bd99fa...`, `yoco_prop.out 1e32828e...`; full list in file. Evidence files `caller_candidate.out`, `fabric_candidate.out`, `yoco_candidate.out`, `yoco_prop.out`, `cmake_candidate.out`, `cmake_wrapper.out`, `neg_controls.out`, `deadfault_test.cpp`, `yoco_prop.cpp`.

## Blocks / next gates

1. Mandatory target: build+run `ctest -R 'index_shared|runtime_tests|fabric_preflight|dist_index_caller'` with HALOMESH_ACCELERATOR_TESTS=ON; confirm 2052/10244 pitch D2D correctness + exact bit parity/oracles. No device here.
2. Test coverage nit: no caller fault for dead **invalid** block list in main; helper+our custom fault prove it; valid-list mutation only exact-array check.
3. No deployment approval; rollback = revert patch / keep old preflight rejects mixed rev before collectives.
