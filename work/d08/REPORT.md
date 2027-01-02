# REPORT.md — d08: build-time A/B arm for the Engram operand plane

## Result

A build-time selector, `HM_ENGRAM_OPERAND_ARM`, now decides whether the pinned
d07 Engram operand plane is part of normal execution. With the arm off (the
default) the three files that carry dispatch, allocation and scrubbing reduce
**byte for byte** to the pinned base, so the default build launches the stock
producer and the stock projection and reserves **0** operand bytes per lane.
With the arm on, those files reduce **byte for byte** to the pinned d07
candidate. Nothing else changes: no kernel, no arithmetic, no launch count, no
runtime knob, no API, and no speed claim. This patch measures nothing and
qualifies nothing.

## What the mechanism is

- `runtime/CMakeLists.txt`: `option(HALOMESH_ENGRAM_OPERAND_ARM ... OFF)`, a
  directory-scoped `add_compile_definitions(HM_ENGRAM_OPERAND_ARM=...)` at
  line 27, and the same `-D` on the `runtime_ops.o` hipcc command. The first
  target is created at line 45, so every target that includes
  `runtime_internal.hpp` in this directory sees one value.
- `runtime/src/runtime_internal.hpp`: the macro default plus a `#error` that
  refuses any value other than 0 or 1.
- `runtime/src/forward.cpp`: three `#if` gates around the operand producer and
  the operand projection.
- `runtime/src/workspace.cpp`: one gate around the two `scratch()` calls.
- `runtime/src/prefix.cpp`: one gate around the two `uniq()` calls.
- `runtime/tests/test_engram_operand_arm.cpp`: a new host-only test, registered
  as ctest `engram_operand_arm`, compiled in both arms.

Six files, +139 / -1 real lines. `runtime/tests/test_runtime.cpp` is untouched.

## Why build-time and not runtime

A runtime knob can differ per node, so one rank could run the operand plane
while a peer runs the stock path. A macro cannot: all ranks load the same
`libhalomesh_runtime.so`, and the definition is directory-scoped so one
artefact cannot mix arms across translation units.

## The two d07 review findings

1. *Normal execution changes even when the deployment disables experimental
   fusions.* Fixed: with the arm off, `forward.cpp`, `workspace.cpp` and
   `prefix.cpp` are byte-identical to the pinned base.
2. *Two additional planes reserved per lane.* Fixed: with the arm off the
   reservation is 0 B. With the arm on it is 1,064,960 B per lane
   (1,048,576 B operand + 16,384 B scale), or 2,129,920 B of arena plus
   1,064,960 B of `private_lane` for ping-pong dual lanes.

## Evidence

All of it is executable and all of it ran on one core under an 800 MiB
address-space cap. `ev/run_all.sh` reruns everything; `ev/evidence.log` is the
captured output.

| Artifact | What it proves | Negative control |
|---|---|---|
| `ev/arm_gate_check.py` | Arm 0 == pinned base and arm 1 == pinned d07 candidate, byte for byte, in all three gated files | Removing the workspace gate, inverting the arm 1 predicate, and the ungated candidate are each detected |
| `ev/layout_plan.py` | Plane constants parsed from the tree cover every index the projection reads; arm 0 reserves 0 B; arm 1 reserves 1,064,960 B per lane | A rank built with a different arm, and a 16-value-group scale plane, are each detected |
| `ev/dispatch_plan.py` | Over 1,788 reachable chunks: arm 0 never selects the operand path, arm 1 selects it only on an unpadded non-allgather chunk, and all three ranks agree | A rank that disagrees on `engram_allgather_embed` is shown to diverge |
| `ev/error_timing.py` | The reject code, its position and the observer set, checked structurally against the real sources | An injected two-argument `reject` and an injected observer between the kernels are each detected |
| `b/runtime/tests/test_engram_operand_arm.cpp` | The shipped host test passes in both arms and refuses a build that made no arm choice | Compiling without the macro fails at the `#error` |

The dispatch planner links the shipped `hip/formats.hpp`,
`hip/engram_operand.hpp` and `runtime/src/engram_allgather.hpp`, and substitutes
the `ProjectionSlice` struct verbatim out of the patched
`runtime_internal.hpp`, so the plan comes from the real code.

## Error timing when the weights are malformed

**No, early rejection on activations does not move externally visible error
timing when the weights are malformed.** Reasons, each checked against the
source rather than assumed:

- Every reject reachable from the Engram block uses the default code
  `HM_NONFINITE` (3). No two-argument `reject` exists in the Engram-reachable
  part of `hip/linear.hip`, in `hip/common.hpp`, in
  `hip/engram_operand.hpp`, or in the Engram producers.
- The weight-side rejects (`s == 255`, `v.code == 255`, `in.scale == 255`,
  the weight NaN flag, the nonfinite epilogue) sit outside every
  `if constexpr (sizeof...(Operand))` region. The scan confirms no `peak<` or
  `quant_strip(` survives into the operand branch of `gemv`, `small_gemm` or
  `gemm`. So a malformed weight rejects in the projection kernel in both arms.
- `hm::reject` is `atomicCAS(err, 0u, code)`: sticky, first writer wins. A
  mixed activation-plus-weight defect therefore leaves code 3 in both arms.
- No host read and no device-side mirror of `device_error` is enqueued between
  the producer and the projection; the scan finds none of
  `check_device_error`, `clear_device_error`, `hipStreamSynchronize`,
  `hipDeviceSynchronize`, `hipMemcpy`, `signal_seq`, `wait_flag`,
  `sync_producer` or `readback` in that window.

| defect | arm 0 rejects in | arm 1 rejects in | raw code | mapped status | fatal |
|---|---|---|---|---|---|
| activation nonfinite | projection | producer | 3 | `kStatusNonfinite` (1) | false |
| weight scale byte 255 | projection | projection | 3 | 1 | false |
| weight NaN flag | projection | projection | 3 | 1 | false |
| weight-induced nonfinite output | projection | projection | 3 | 1 | false |
| activation and weight together | projection | producer | 3 | 1 | false |

`check_device_error` returns `HM_ENGINE_E_HIP` for any non-zero word, and
`map_device_error(3, fatal)` returns `kStatusNonfinite` with `fatal == false`.
Both arms therefore produce the same externally visible status, the same raw
code and the same fatal flag.

**Falsifiable condition.** If a device-side mirror (`signal_seq`) or a host
`check_device_error` were ever enqueued between the Engram producer and the
Engram projection, an activation defect would become observable one kernel
earlier in arm 1. `ev/error_timing.py` is the guard: it fails the moment such a
call appears in that window.

## Assumptions, stated exactly

- A1. `ProjectionSlice::launch` and `tile` are pure `constexpr` functions of
  `(original, offset, live, fp8)`, so gating their call site cannot change
  behaviour.
- A2. `ops::set_ctx` sets the thread-local `g_stream` and `g_err`;
  `forward_execute` and the ping-pong `compute` lambda both call it with the
  engine whose `ctx_of(...)` the projection uses, so producer and projection
  are enqueued on one stream.
- A3. Every Engram-reachable reject uses `HM_NONFINITE`; the only other code in
  the tree, `reject(err, HM_INVALID_ARGUMENT)` in `hip/attention_tile.hpp`,
  is outside the Engram block.
- A4. No observer of `device_error` sits between the producer and the
  projection. Checked, not assumed.
- A5. `cnt <= kEngramChunkRows = 256` always, because `chunk = kEngramChunkRows`
  and `cnt = min(tile.original - tile.offset, rows - r0)`. The operand
  projection's `rows > hm::operand_rows` bound therefore cannot fire in
  production.
- A6. `uniq` is `if (p && p != p0) zero_dev(p, n)`, so a null plane is a no-op
  and gating it is behaviour-preserving.
- A7. The macro is directory-scoped, so one artefact cannot mix arms and all
  ranks agree.

## Numbers a later hardware run needs

- **Bytes.** Arm 0 extra: 0. Arm 1 extra: 1,064,960 B per lane; dual lanes
  2,129,920 B arena plus 1,064,960 B `private_lane`. The operand plane is
  exactly the size of the `eng_embed` plane it parallels.
- **Launches and synchronisation rounds.** Unchanged in both arms: one producer
  launch and one projection launch per chunk, no added host synchronisation, no
  added stream, no added copy.
- **Lifetime.** The planes live in the same arena as the other Engram scratch
  and are scrubbed by the same `scrub_lane_scratch` pass in arm 1.
- **Floating point.** Unchanged. Arm 0 runs the base arithmetic; arm 1 runs the
  pinned d07 arithmetic, whose own differential test is unchanged and still
  compiled.
- **Fallback.** None and none needed. A padded chunk keeps the stock producer
  and the stock projection in both arms; the arm is a build decision, not a
  runtime fallback.
- **First failure.** A build that does not define the macro still compiles
  (default 0) for the library, but the new test refuses to build, so an
  unconfigured build cannot silently claim an arm it did not choose. A value
  other than 0 or 1 fails at the `#error` in `runtime_internal.hpp`.
- **Overhead and extra speculation.** None in either arm. The selector is a
  preprocessor gate, so it adds no branch, no load, no launch and no
  synchronisation round, and it introduces no speculative work of any kind.
- **Comparison baseline.** The only references this cycle can compare against
  are the pinned base (which is exactly arm 0) and the pinned d07 candidate
  (which is exactly arm 1). No measured "strongest known qualified option"
  exists for the Engram projection here, and no phase fraction is assumed.

## Corrections kept on the record

The first dispatch planner swept arbitrary `(original, offset)` pairs and
failed its own `cnt >= 1` check. That was a modelling error, not an engine
finding: `ProjectionSlice` requires `offset < original`, which is what
`prompt_shape` guarantees at the Engram call site. The sweep was constrained to
reachable states and the check now passes. The unbounded probe described above
is the part of that investigation that survived and is reported as an
observation, not as a claim.

## A/B caveats this instrument exposed

- **The allgather fusion silently bypasses the arm.** Over 1,788 reachable
  chunks, arm 1 took the operand path on 531. With
  `engram_allgather_embed` ready and the default `min_rows = 64`, only 9 of
  those survive; with it off, 522. An A/B run with allgather enabled compares
  two nearly identical paths and will read as "no effect". Pin
  `engram_allgather_embed` for both arms.
- **The bypass is a runtime flag, so the arm can diverge per rank.** 118 of the
  swept shapes change their arm 1 path depending on that flag. The arm itself is
  build-time and cannot diverge; whether it is exercised can.

## Observation outside this patch

`prompt_shape` returns a `prompt_slice` only when
`rows <= slice.original - slice.offset`, and that contract is what makes the
chunk walk progress. Its pipe branch returns `{plan.rows.size(), base}` without
that guarantee. Probing 408 shapes without the contract, 197 reach a tile whose
offset is at or past its trimmed original, where the chunk count becomes zero
and the walk stops advancing. This patch neither introduces nor fixes that, and
I did not establish that the pipe branch is reachable with
`rows > original - offset` at the Engram call site. Flagged for the owner.

## Limitations and what is not verified

[Local workflow details omitted.]
  deployed, approved or merged.
- No speed claim. This patch is 0x by construction: it changes which of two
  already-reviewed texts compiles, not what either of them computes.
- The operand kernels, the operand producer and `hm_engram_operand_projection`
  stay compiled in arm 0. They are not dead: `runtime/tests/test_runtime.cpp`,
  which this assignment forbids me to change, calls them unconditionally, so
  compiling them out would break the default build. Once the separate test
  assignment gates `test_engram_operand_differential` on the arm, the machinery
  can be compiled out too. That is the one residual.
- The shipped test was compiled and run here with g++ 16.2.1 and clang 23.1.8 on
  the host. It was not compiled by hipcc, and the HIP translation units were not
  compiled at all.
- Independent paired review under `review policy` is mandatory and is not
  mine to request.

## Falsifiable conditions, and why this is incremental

This instrument is deliberately incremental: it adds no speed. The arm it
selects claims one activation conversion per 32-value group instead of one per
output-column tile, and whether that pays is exactly what it exists to measure.

For the arm to qualify at all it must show, on the four-dimensional contract
(TTFT cold/warm/queued, decode solo/concurrent/slowest-stream/ITL p99, cold
prefill short and long, exact greedy and `temp > 0` parity), a reproduced win
with allgather pinned, both builds from one commit, same `TARGET_GPU_ARCH`,
same weights, interleaved A/B/A/B, at least five measured runs per side. A
3x or greater claim additionally needs the measured phase fraction that makes
the conversion pass a material share of the projection, which no measurement in
this cycle establishes.

## Commands

```
# from work/d08
./ev/run_all.sh                       # reruns every artifact, one core, 800 MiB cap

# the deliverable patch
cp -a /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/d07/candidate verify/tree
(cd verify/tree && patch -p1 --fuzz=0 < ../../d08-engram-operand-arm.patch)
```

The patch applied with `--fuzz=0`, produced no `.rej` and no offsets, and the
result was byte-identical to the working tree it was generated from.

## Checksums (sha256)

```
c738d1b0da566b536620eb330c88a82fd14f27be224eb6d7f189f9fb9a6fcd10  d08-engram-operand-arm.patch
96bfb9823e668cbb0cebbd68855b9492efc4dff78848ce3370d8c417c0bf5b9a  PLAN.md
7e846659020e98a8d2b9126841e592a6b65b1de9c07aa5671cda0a2e521676d1  ev/arm_gate_check.py
f4b0b0028c52b95f279c2e30d96d72c0c0087f33c6e585de1a7b1dbcbd5ca4e2  ev/layout_plan.py
be4b1ef04967fb7ad670775ecedd85d23c906c8a3c07f3d856b48526c879a27b  ev/dispatch_plan.py
6ce663df986fd1c69e2e84dc91e6b44216ed9b77c7477847b1a2d5c64382d104  ev/dispatch_plan.tmpl.cpp
745d32ba774b9eee475acf60660addee1ff74c1d013d42635e94a8cc6787299d  ev/error_timing.py
065d6d549ef031c1359d4cd3f5297bb49f3c387425338e5ee3f8ee57fd4133c8  ev/run_all.sh
13dd4bbbf27cd55635013dfde950f90a1e226baf0f6d58a07ceb1ffaa6efe3e7  ev/evidence.log
5a036410ea1dedaa3202ffeb11d7ec8a13ac76912193b1bc8dabfbe9f9f27056  b/runtime/tests/test_engram_operand_arm.cpp
```

## Artifact paths (relative to `work/d08/`)

- `d08-engram-operand-arm.patch` — the deliverable, incremental against
  `pinned/d07/candidate`, `-p1`, zero fuzz.
- `PLAN.md` — written before implementation.
- `ev/` — the evidence harness and `evidence.log`.
- `a/`, `b/`, `base.orig/` — the pristine candidate, the patched tree and the
  pinned base, kept so every artifact is rerunnable.
