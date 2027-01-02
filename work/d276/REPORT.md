# D276 | C | 2026-12-30 | C20→C21 batch launch-status propagation

**Decision.** Delivered `c21.patch` (zero-offset, `-p1 -F0`, applies cleanly
against pinned C20 with no offset/fuzz; six files: 3 production + CMake + 2
additive test files). C20's `hmrt::ops::attention_kv_build_batch` returned
`void`; C21 returns `hm_engine_status_t` with the exact split-route check
(`hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP`) and the
only caller (`hmrt::do_attention_layer`, `forward.cpp:1438-1444`) checks it
before `used +=`, descriptor setup and `hm_sparse_mla`. No device sync added.
Successful `run.sh`: all extracted CPU tests plus additive test PASS
(`test_attn_batch_launch: checks=1544 fails=0 PASS`), g++/clang++ identical,
and both mutation controls (caller guard removed; wrapper status weakened)
are caught at the failure-injection assertion.

## Inputs, binding, missing-input note

Verified before work with `sha256sum -c --quiet`:

- `cycle/pinned/c20/manifest.sha256` hash
  `161a18901922f8700eec65bff94d05abdef614c6a0a65786665fe8e536f1d2fa` — OK.
- `cycle/compare-v1/c20-launch/manifest.sha256` — OK.
- `cycle/compare-v1/d252/manifest.sha256` — OK.
- `cycle/compare-v1/d218/manifest.sha256` — OK.
- `inputs.sha256` binds the above manifests, the four shipped c20-launch
  prototype files (probe.cpp, extract.py, host.sh, launch.inc), dispatch
  `d276.md`, and `wave-c.md`; `run.sh` rechecks it from the review root.
- Missing input report: `c20-launch/inputs.sha256` lists six original study
  files that were not shipped in the packet (`PLAN.md`, `counts.py`, `scan.py`,
  `adjacent.sh`, `rerun.sh`, `supplied.sh`). Every shipped prototype file
  matches its listed hash, and `c20-launch/manifest.sha256` binds all shipped
  files. No other workspace was accessed.

## C20 baseline reproduction (unchanged prototype)

Copied `c20-launch/` to scratch, set `P=$review/cycle/pinned/c20`, ran
`bash host.sh` under `flock -x limits/0 taskset -c 0`. Full captured output is
`baseline-repro.log` (same failing signature as supplied host.log):

- `C20 mode=2 build_attempts=3 consumer_calls=3 rc=0 bad_window_cols=0/8192/4096`
- `C20 mode=1 build_attempts=2 consumer_calls=2 rc=2 bad_window_cols=0/0/0`
- success modes 0/3/4: `build_attempts=3 consumer_calls=3 rc=0
  bad_window_cols=0/0/0`; ratio-1 case `roll p=409600 count=111 cr=1 ... OK`.
- v8 control (before route): `mode=2 ... bad_window_cols=0/8192/0`.
- Toolchain/cost of that reproduction: compiler rss 323712 KiB, test rss
  342076 KiB, tool wall 22.12 s including compile.

## Exact delta and changed symbols

Against pinned `cycle/pinned/c20/candidate` (paths in patch are `a/... b/...`,
line numbers below are patched-line numbers in the applied tree):

| File | Change |
|---|---|
| `runtime/src/runtime_internal.hpp:2596-2601` | `hmrt::ops::attention_kv_build_batch` declaration: `void` → `hm_engine_status_t` (same defaults `reuse=false, roll=false, roll_first=false`). |
| `runtime/src/runtime_ops.hip:5468-5479` | `hmrt::ops::attention_kv_build_batch` definition: `void` → `hm_engine_status_t`; added `return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;` at 5478, identical to `attention_kv_build_split` at 5489 and `split_kv_indices` at 5498. No new launch/sync. |
| `runtime/src/forward.cpp:1438-1444` | Only caller `hmrt::do_attention_layer` batch loop: `st = ops::attention_kv_build_batch(...)` plus `if (st != HM_ENGINE_OK) return st;` immediately after the call, before `used += batch.slots()` and consumer setup; mirrors `SplitKvRun::run()` check (`st = run.run(); if (st != HM_ENGINE_OK) return st;`). Status propagates through the `launch` lambda and checked by its caller (`forward.cpp:1984/2016/2029/2033`). |
| `runtime/CMakeLists.txt:154,168-172` | Adds `test_attn_batch_launch` target to the no-GPU-runtime CPU test loop and generation of `attn_batch_launch_host.inc` from `extract_attn_batch_launch.py`. |
| `runtime/tests/extract_attn_batch_launch.py` (new, 107 lines) | Extracts real `attention_kv_build_batch` wrapper, real `k_attn_kv_build_batch` kernel + helpers, and real `do_attention_layer` batch caller loop; replaces only the GPU launch expression with a scalar grid simulation and `hipGetLastError` stub. Preserves the production return line and caller guard verbatim. |
| `runtime/tests/test_attn_batch_launch.cpp` (new, 512 lines) | Additive host test + independent reference oracle (`tests/reference.hpp`): 1544 checks over cr=2 (layer 14 / HM_SOURCE_14) and cr=1 (layer 20 / HM_SOURCE_20), p=409600, 3×64-row chunks, rolling/selected/reuse. |

All other callers: repository-wide search finds exactly one caller
(`forward.cpp:1438`) of `attention_kv_build_batch`; no other call sites exist
in the candidate tree.

## Additive test coverage and observed results

Fixture: synthetic packed windows and page latents (no real weights), scalar
execution of the extracted production kernel, independent `ref::` oracle for
window rows (`ref::bf/e4/power`) and pick rows (`ref::bf/e2/e4`), `hm_sparse_mla`
stub verifying descriptor fields, every 640-col index (`attention_index`),
and every visible window/pick BF16 word by `memcmp`.

For each ratio (`cr=2`, `cr=1`):
- Success unchanged: rolling (`stable=false`), selected fresh (`stable=true,
  reuse=false`), selected reuse (`stable=true, reuse=true`, primed by fresh).
  Observed per run: `attempts=3 grid_calls=3 consumers=3`, grid blocks rolling
  `98624`, selected `98880`, reuse `576` (exact per-chunk x/y checked:
  rolling chunk0 x=515,y=64; chunks1-2 x=513,y=64; selected x=515,y=64;
  reuse x=3,y=64), `checked_window=24576`, `checked_pick=98304`,
  `bad_window=0 bad_pick=0 bad_pos=0 sync=0 get_calls=3 device_errors=0`.
- Failure injection at first (fail_at=1), middle (2), last (3) chunk, both
  one-shot (`sticky=false`, later builds would succeed if retried) and sticky
  consumer (`sticky=true`, consumer would return `HM_HIP_ERROR` if invoked),
  for rolling, selected fresh and primed reuse. Observed for fail_at=k:
  `rc == HM_ENGINE_E_HIP` exact, `attempts=k`, `grid_calls=k-1`,
  `grid_blocks` equal sum of chunks 0..k-2 exact dims, `consumers=k-1`,
  `post_failure_consumers=0`, checked columns `(k-1)*8192` window and
  `(k-1)*32768` pick, `bad_*=0`, `sync=0`, `get_calls=k`,
  `device_errors=0`, simulated `hipGetLastError` cleared to `hipSuccess`.
- Retry immediately after every failure on the same buffers (no re-poison for
  rolling/selected-fresh retry; primed state for reuse): `HM_ENGINE_OK`,
  full 3/3/3 counts, exact grid blocks/dims, full window+pick content checks,
  `bad_*=0` — proves partial state is fully rewritten and error state is
  consumed.
- `no extra device work`: per-run grid call count, per-chunk grid x/y, total
  blocks, consumer calls, and exact checked column counts asserted; sync stubs
  (`hipDeviceSynchronize`, `hipStreamSynchronize`, `hipEventSynchronize`)
  count zero; `hipGetLastError` call count equals build attempts (one check
  per attempt, none on success/failure branches elsewhere).

Exact output of the three tests (g++ release) is `results.txt` (82 lines):
- `test_split_kv: columns=20971520 gathers=3 passed`
- `test_split_kv_faults`: `chunks=10 columns_per_success=409600`,
  `RESULT checks=1325542 fails=0 PASS`
- `test_attn_batch_launch: checks=1544 fails=0 PASS`

`./run.sh` (locks core 0 via `flock -x $review/cycle/limits/0 taskset -c 0`,
verifies inputs/manifests, applies patch with `--fuzz=0` and checks no
offset/fuzz message, checks `patched.sha256`, compiles with
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
runs, compares g++ output to `results.txt`, then clang++ output to g++):

- g++ 16.2.1: tests PASS, `launch test wall 9.12-9.27 s maxrss 107160-107348 KiB`.
- clang 23.1.8: output identical to g++, `launch test wall 6.64-6.88 s
  maxrss 107076-107352 KiB`.
- Extract CPU tests on patched tree: identical to pinned C20 results above
  (`extract_split_kv.py` still parses the patched sources).
- Mutation controls (fresh patched copy, same flags):
  - caller guard removed (`forward.cpp:1444` → `(void)st;`): caught `rc=1`,
    first failure `FAIL ...test_attn_batch_launch.cpp:478: rc == HM_ENGINE_E_HIP`
    (consumer ran on failed launch; also consumer-count/post-failure checks).
  - wrapper status weakened (`runtime_ops.hip:5478` → returns
    `HM_ENGINE_OK` on both branches while still calling `hipGetLastError`):
    caught `rc=1`, same failure at line 478.
  - Also checked unpatched C20 against the additive test: caught `rc=1`
    (first check hit: `s.get_calls == kTestChunks`, since C20 never calls
    `hipGetLastError`), matching baseline stale-window evidence.
- `run.sh` completed `all checks OK` in final clean-tree rerun; observed tool
  wall 71.08 s / 214.57 s across two runs (dominated by waiting on the shared
  `limits/0` flock; inner measured test walls above, compiles ~1 s each,
  mutations ~3 s total).

## Status classification

- **L3 host integration + L2 scalar simulation of extracted production code**:
  VERIFIED (ran): patch applies zero-offset; extracted CPU tests unchanged
  pass; additive test passes on both compilers; both mutations caught;
  baseline C20 prototype reproduced stale window `0/8192/4096`.
- **L1 reference oracle**: VERIFIED for window/pick decode against
  `tests/reference.hpp` within the additive fixture; not a target-arithmetic
  claim.
- **Native HIP build / device execution / ISA / weights / timing**: NOT RUN
  (forbidden by brief; coordinator cross-builds and pins).

## Unobservable asynchronous failures (separate)

The added check observes only **immediate host-side launch/submission errors**
from `hipGetLastError()` after the kernel-enqueue expression, exactly like the
split route. Failures that occur **asynchronously during execution of an
already-queued kernel** — e.g., device-side illegal access, trap, or the
kernel's `unsigned *err` / `g_err` device error marker written by
`hm::reject`/`unpack_*` — are NOT observable at this host check without adding
a stream/device synchronize or readback. No sync was added (per requirement);
those asynchronous faults remain on the existing downstream `device_error`
completion contract and are not tested or claimed here. The simulated missing
submission models a launch that never queued (no grid execution), not an
in-flight asynchronous fault.

## Gaps / uncertainty

- No HIP/ROCm compile, link, CMake configure, or GPU run in this environment
  (CMake requires hipcc/libs); the exact CMake target integration is by
  inspection + standalone g++/clang++ compilation with the same flags/include
  set. Coordinator must cross-build with `HALOMESH_TIER1_EAGER_FUSIONS=0/1`
  and run `ctest`/tests.
- Test uses synthetic packed windows/pages and scalar grid simulation; not
  real weights, not native arithmetic parity, not device timing.
- `reuse=true` failure/retry scenarios run on buffers primed by a fresh
  selected success in the same fixture (mirrors production reuse contract);
  they verify launch/guard/count/status/window behavior and pick rows prepared
  by the fresh call.
- `c20-launch` `inputs.sha256` missing six unshipped study files noted above.

## Integration handoff / next named test for coordinator C

Artifacts in `work/d276` (no tracked edits, no commit):
`PLAN.md`, `REPORT.md`, `c21.patch`, `run.sh`, `results.txt`,
`patched.sha256`, `inputs.sha256`, `manifest.sha256`, `baseline-repro.log`.

Reproduce:
```
cd work/d276 && ./run.sh
```
Coordinator integration:
1. Apply `c21.patch` with `patch -p1 --fuzz=0` on pinned C20 candidate
   (verified zero-offset, matches `patched.sha256`).
2. Cross-build with HIP/CMake (both `HALOMESH_TIER1_EAGER_FUSIONS` settings)
   and run `test_split_kv`, `test_split_kv_faults`, `test_attn_batch_launch`.
3. Pin C21 after build/test evidence and independent review.

Named next test for coordinator C: **`next-c-batch-launch-device-fault`** —
on the dev/device build machine, run `test_attn_batch_launch` plus a device
parity test that injects a real launch configuration failure (or unsupported
launch) at first/middle/last chunk of the 3×64-row p=409600 route, asserts
`HM_ENGINE_E_HIP` and no consumer submission/reads after failure, then retry
and compare exact outputs against success at cr=1/cr=2, selected/reuse and
rolling; separately verify how asynchronous device faults (/`device_error`
marker) are surfaced at end-of-step without adding a host sync.
