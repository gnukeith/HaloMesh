# D276 · C20→C21 rolling-cache launch failure propagation · PLAN

## Decision
Whether an immediate launch error from the batch key producer
(`ops::attention_kv_build_batch`) reaches the caller before the attention
consumer (`hm_sparse_mla`) on the C20 unselected rolling/selected batch route,
returning `HM_ENGINE_E_HIP` with no consumer on or after the failed submission
and no new device sync. If yes, deliver the minimal zero-offset C21 patch
(two source symbols + caller check + additive host tests) for coordinator C.

## Inputs (read-only, bound before work)
- Pinned C20 manifest: `161a18901922f8700eec65bff94d05abdef614c6a0a65786665fe8e536f1d2fa`
  (`cycle/pinned/c20/manifest.sha256`, verified `sha256sum -c --quiet`).
- `c20-launch/` prototype: manifest verified OK; `inputs.sha256` names six
  original study files not shipped in the packet (`PLAN.md`, `counts.py`,
  `scan.py`, `adjacent.sh`, `rerun.sh`, `supplied.sh`); every shipped file
  (extract.py, host.sh, probe.cpp, launch.inc) is bound by `manifest.sha256`.
- `d252/`, `d218/` successful-path control manifests verified OK.

## Hypothesis
C20 `attention_kv_build_batch` returns `void` and ignores `hipGetLastError()`;
`forward.cpp:1438` submits `hm_sparse_mla` for the same chunk unconditionally.
Simulated launch failure at chunk 2 of 3 (p=409600, 3x64 rows, layer14 cr=2)
therefore consumes stale rolling window rows in chunk 2 and leaves 4096 stale
window columns in chunk 3. Fix: return `hm_engine_status_t` with the same
immediate `hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP`
check used by `attention_kv_build_split`, and check `st` at the only caller
before `used += batch.slots()` / descriptor setup / consumer launch.

## Falsifier
Any of:
1. Baseline prototype does not show stale window entries on the non-sticky
   second-submission miss (`bad_window_cols=0/8192/4096`, `rc=0`); or
2. Patched code still invokes `hm_sparse_mla` on or after a failed build, or
   returns any status other than `HM_ENGINE_E_HIP`, or leaks stale rows on a
   retry; or
3. Patched success paths change launch count, consumer count, or window
   contents for cr=1/cr=2, rolling/selected, reuse on/off; or
4. A mutation that removes the caller guard (or the launch-error return) is
   not caught by the additive host test; or
5. Extracted CPU tests (`test_split_kv`, `test_split_kv_faults`) fail.

## Work plan
1. Copy `c20-launch` files into `work/d276/baseline/`, run unchanged against
   the c20 pin under lock 0 to confirm the failing signature.
2. Build a temp patched copy of pinned c20 candidate in `work/d276/.build.*`;
   generate `c21.patch` (zero-offset, `-p1`, applies with `patch -F0`).
3. Add additive host tests to the patch:
   - `runtime/tests/test_attn_batch_launch.cpp` +
     `runtime/tests/extract_attn_batch_launch.py`: extracted-CPU-test style
     host fixture around the real patched `attention_kv_build_batch` wrapper,
     real `k_attn_kv_build_batch` kernel and real caller loop from
     `forward.cpp`, with simulated launch failure at first/middle/last chunk,
     sticky and non-sticky miss, retry after failure, cr=1/cr=2,
     rolling/selected, reuse off/on; asserts exact status, no consumer on or
     after failure, exact build/consumer/grid-block counts and grid
     dimensions (no extra device work), exact stale counts = 0, and unchanged
     success outputs.
   - Keep `test_split_kv.cpp`/`test_split_kv_faults.cpp`/`extract_split_kv.py`
     able to run unchanged.
4. Run extracted CPU tests on patched copy (g++ release flags) and new test;
   run the negative mutation control (strip caller guard) to prove the test
   catches it.
5. Write REPORT.md with bytes, hashes, commands, observed statuses, cost,
   gaps, unobservable asynchronous failures separated, integration + next test.

## Constraints
Dev CPU only, one core/lock 0: `flock -x .../limits/0 taskset -c 0 COMMAND`.
No HIP build, no network, no tracked edits, no commits. Flags
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
650 MiB RSS / 64 MiB scratch, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, TMPDIR=work/d276.
