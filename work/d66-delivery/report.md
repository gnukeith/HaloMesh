# D66 profile repair after J79

Working tree: `work/d66-profile` (pristine `reference-v8` + D59 SHA256
`5007cf0bc189bd7b1d890376175e02a5568323eb634b20fc6c6049652b0a2f15` + repairs).
Delta: `work/d66-delivery/d66_profile_delta_vs_v8.patch` (applies cleanly to
`reference-v8` with `patch -p1`).

## J79 issue resolution

1. **Failed runtime steps published timing samples (`engine.cpp`).**
   - Split runtime commit into `StepScope::seal()` / `seal_step()` (finalize
     host/GPU validity + sync, hold one `BucketStats pending_delta_`) and
     `publish_pending()` / `discard_pending()` via `finish_publication()`.
   - `forward_execute` seals at the same end-event point (same sync/elapsed
     computation, no extra GPU work/barrier). Both `run_step` (host rank 0) and
     `run_worker` publish only after `execute_and_clear_images()` **and**
     `snapshot_publish()` succeed; either failure discards the pending sample.
   - End-event sync failure still returns the caller error, records
     incomplete/gpu_unavailable immediately, and leaves nothing pending.
   - Old `finish()` / `commit_step()` immediate-publish behavior kept for
     existing tests/API.

2. **Shared/route counter labels (`forward.cpp`, `step_profile.hpp`).**
   - Renamed to `route_api_dispatch` / `shared_api_dispatch` (fields, notes,
     capture guard, graph properties, host/GPU output). Counts are combined
     API dispatches, matching grouped/dedup/persistent call sites; no claim of
     single-kernel fusion.
   - Shared time is marked inseparable: `shared_ms_in_moe_routed=1` on both
     summary lines, enum comment, and `do_ffn` comment; shared work remains in
     `moe_routed_ms`, `moe_shared_ms` stays reserved/zero.

3. **Stale capture/step guard generation isolation.**
   - Generation advances on `shutdown()` and `init()`/`reset_state()` as well
     as `begin_step()`. `finish_step()` takes expected generation and rejects
     mismatch before mutating. `StepScope::set_bucket/finish/seal/destructor`
     and `abort_step()` check generation/active before mutating thread/step
     state; stale finish returns failure, stale destructor is inert.
   - `CaptureSuppressGuard` records generation + bases; `route/shared` getters
     and `observable()` require live generation; stale destructor increments
     stale-scope count and never decrements a newer capture's suppress depth.
   - Unfinished capture guards (`suppress_depth_ > 0`) reject commit as
     unfinished (counted alongside open stage frames); abort counts both.
   - Pending publication carries its generation and is discarded on new
     step/shutdown/reset or stale publish.

4. **GPU summary counters with GPU-valid denominator.**
   - `BucketStats` now keeps host counters (`graph_captures`, `graph_replays`,
     `fusion_unobservable`, `suppressed_frames`, `route/shared_api_dispatch`)
     and separate `gpu_*` valid-sample counters. Host line uses host counters
     over `n=host_steps`; GPU line uses GPU counters over `n=gpu_steps`;
     `format_bucket_extra` chooses GPU fusion-unobservable for GPU lines.

5. **Concurrent-lane invariant + CMake registration.**
   - Replaced bounded-work assertion with exact interval conservation:
     `work + gap == wall + overlap`, plus `gap <= wall` and `overlap <= work`;
     same conservation check added to the two scripted overlap tests.
   - Registered `test_step_profile` in `kernels/runtime/CMakeLists.txt`
     (header-only target including `Threads::Threads`, `add_test`).

## Tests added (existing 24 preserved, 28 total)

- `runtime_boundary_publication_after_cleanup_and_snapshot`: both host/worker
  exits, forward/image/snapshot failure matrix, success, sealed sync failure;
  checks no partial publication and no stuck pending.
- `stale_capture_guard_rejected_and_generation_isolated`: unfinished guard
  rejects commit; stale guard destroyed during next capture records no extra
  events and each replay counts its own shared dispatch.
- `stale_step_scope_generation_isolated_across_shutdown`: stale `finish()`
  rejected after shutdown/reinit without touching new step; stale destructor
  cannot abort live step.
- `gpu_summary_counters_follow_gpu_denominator`: 2 host / 1 GPU-valid replay
  steps emit host `n=2 replays=2 route_api_dispatch=2 shared_api_dispatch=2`
  and GPU `n=1 replays=1 route_api_dispatch=1 shared_api_dispatch=1`.

## Commands (all CPU core 7, fake events only)

```sh
# tests (from work/d66-profile)
taskset -c 7 g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math \
  -ffp-contract=off -g -Ikernels/runtime/src \
  kernels/runtime/tests/test_step_profile.cpp -pthread -o .test/tp_gcc
taskset -c 7 ./.test/tp_gcc

taskset -c 7 clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math \
  -ffp-contract=off -Ikernels/runtime/src \
  kernels/runtime/tests/test_step_profile.cpp -pthread -o .test/tp_clang
taskset -c 7 ./.test/tp_clang

taskset -c 7 clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math \
  -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all \
  -Ikernels/runtime/src kernels/runtime/tests/test_step_profile.cpp \
  -pthread -o .test/tp_clang_san
taskset -c 7 ./.test/tp_clang_san

# CMake registration (fake kernel archive; test target only)
ar rcs .test/fake_kernels.a
taskset -c 7 cmake -S kernels/runtime -B .test/cmake -DTARGET_GPU_ARCH=gfx1151 \
  -DHALOMESH_KERNEL_ARCHIVE="$PWD/.test/fake_kernels.a"
taskset -c 7 cmake --build .test/cmake --target test_step_profile -j2
taskset -c 7 ctest --test-dir .test/cmake -R '^test_step_profile$' --output-on-failure

# host syntax (gen unicode header into .test/gen)
INC="-Ikernels/runtime/include -Ikernels/runtime/src -Ikernels/include -Ikernels/transport/include -I.test/gen"
for f in kernels/runtime/src/*.cpp; do
  taskset -c 7 g++ -std=c++20 -fsyntax-only -D__HIP_PLATFORM_AMD__ \
    -DHM_TIER1_EAGER_FUSIONS=0 $INC "$f"
done
for f in kernels/runtime/src/{engine,forward,collectives,dspine2}.cpp; do
  taskset -c 7 clang++ -std=c++20 -fsyntax-only -D__HIP_PLATFORM_AMD__ \
    -DHM_TIER1_EAGER_FUSIONS=0 $INC "$f"
done

# standalone patch replay
patch -p1 < d66_profile_delta_vs_v8.patch && g++ ... test_step_profile.cpp
```

Results: GCC O2 28/28 pass; Clang O2 28/28 pass; Clang ASan+UBSan 28/28 pass
(10 extra repeats clean); CTest `test_step_profile` 1/1; GCC syntax all
runtime sources clean; Clang syntax 4 modified sources clean. GCC ASan/UBSan
runtime unavailable on host (`libasan.so.8.0.0` missing), so sanitizer run used
Clang. Full log: `work/d66-delivery/test-and-checks.log`.

## Checksums (SHA-256)

- delta patch: `0f7460b8335fbbe0a6ed13563fa0e93e071f9234f278c619b1477bd4df4a4a5d`
- `kernels/runtime/src/step_profile.hpp`: `1202a98c0e570ed6c978d7827bc0821dcdc4347899b53b6365d823ed5202b281`
- `kernels/runtime/tests/test_step_profile.cpp`: `c37ecfc132c7984ff19fbe2285998bed215066d01479bdafdf9fcfdb4d7773d3`
- `kernels/runtime/src/engine.cpp`: `a877626fac6436f519eb212e6d61d331f9c753858222afde79854eca0cbc79b1`
- `kernels/runtime/src/forward.cpp`: `643c14d46571a7cfd6460ccd32c6883c4703219686469eeb2edbededdf83b3c9`
- `kernels/runtime/src/collectives.cpp`: `b13c54f69ecb03836d2afbde2e81901bf04ae90349f7d8cbda32350ff6e6356b`
- `kernels/runtime/src/dspine2.cpp`: `1622a6cb940712ba9f3ff6789f271431883a75f6316a74ae71a68f6d68b862c9`
- `kernels/runtime/src/runtime_internal.hpp`: `b872085005394a7f2ee9ff0c795303a6a59af4017f21ab8097df11f0095c4fff`
- `kernels/runtime/CMakeLists.txt`: `48158a0d721dad8c91c5f9cfc34e698f3efa2ddb81c3868dc42bc37e508f7fe9`
- input D59 patch: `5007cf0bc189bd7b1d890376175e02a5568323eb634b20fc6c6049652b0a2f15`

## Limits

Host GCC/Clang + Clang ASan/UBSan + fake event/clock tests only; no GPU/target
run, no real inputs, no network, no deployment/commits. CMake test registration
validated with fake archive for `test_step_profile` target only.
