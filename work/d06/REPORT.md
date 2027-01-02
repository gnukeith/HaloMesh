# REPORT — d06 device differential for the Engram operand plane

Deliverable: `work/d06/test_runtime.cpp.patch` (8954 bytes, sha256
`285044398235afa38bdbae3ac0c96aa3036d3d23b85a7a97889257eef1638b5e`), a purely
additive two-hunk unified diff on
`pinned/d05/candidate/runtime/tests/test_runtime.cpp` (base sha256
`b69c9680eed6ab808443a3aa866a0ff75e8e79800ae84cad6f56bc43f53a6a21`).
No production file, no existing test and no other file was touched.

## What the patch adds
1. `engram_operand_slot()` — a bounded deterministic generator for one
   272-byte Engram row slot.
2. `test_engram_operand_differential()` — the device differential, called from
   `main()` right after `test_engram_pipeline()`.

## The differential
Expected values come only from the native stock path:
`ops::dequant_engram_rows` then `hm_fp8_ue8m0_gemm_wmma_bf16`.
The subject is `ops::dequant_engram_operand_rows` then
`hm_engram_operand_projection`. Nothing from `hip/engram_operand.hpp` is used
to derive an expectation. Comparison is bitwise on every one of the
`rows * 25600` FP32 outputs, with the first differing row, column and both bit
patterns printed.

| Case | Coverage |
|---|---|
| Shapes | rows 1, 2, 16, 17, 32, 33, 64, 65, 100, 256 — gemv, small1, small2, gemm64, gemm128 |
| Padding | rows 17/33/65/100 force tile padding; both planes are filled with 0xFF outside the live rows |
| Alias | operand planes poisoned during the stock run, stock plane poisoned during the operand run, and the stock plane must still hold its poison afterwards |
| Guard | live ticket 1 through `decode->engram[0]`; stale ticket 0 must reject on both paths and leave codes 0 with scale byte 105 |
| Nonfinite | FP8 NaN code 0x7f and 448 x 2^127 = inf; both paths must set the device error |
| Status | `HM_OK` per launch, `check_device_error` after every launch, `HM_INVALID_ARGUMENT` for rows 0 and 257 |

## Host evidence (this machine, no HIP, no device)

    cd work/d06/host
    clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
      -I <candidate>/hip -o fixture_check fixture_check.cpp
    ulimit -v 786432; ulimit -f 16384; taskset -c 4 ./fixture_check

    A payload: 2048 slots, 131072 groups, 71312 floor, 59760 dominant, max|a|=1.75
    B weights: 52428800 bytes, 51200 scales, max|w|=104, worst sum 372736
    C model: 344132 finite groups agree, 55868 rejected by both
    D nonfinite fixture: NaN and inf both reject
    E scale bytes: reachable 105..247, poison 0xff is inf
    fixture_check: all checks passed

    clang++ ... -o binding_check binding_check.cpp && taskset -c 4 ./binding_check
    binding_check: all checks passed

`binding_check` compiles the added code verbatim against declarations that
mirror the pinned candidate and runs it against host models of the documented
contracts. It is warning-clean under the project's own flags with both clang++
23.1.8 and g++ 16.2.1, peaks at 212 MB RSS and runs in 0.13 s on one core.

## Bounds, justified
- Payload 557,056 B, weights 52,428,800 B, scales 51,200 B, planes 1,048,576 B
  each plus 16,384 B, two output planes of 26.2 MB. Device total about 108 MiB.
- Every generator index was recomputed in 64-bit and compared with the 32-bit
  expression for all 52,428,800 weight bytes: no unsigned wrap.
- No fixture byte reaches the FP8 NaN magnitude 127 and no scale reaches 255, so
  the normal fixture cannot reject. The host model confirms all 131,072 payload
  groups are finite.
- Worst-case dot product 1.75 x 104 x 2048 = 372,736, far below FLT_MAX.
- The scale byte round-trip is exact over the whole 15-bit activation magnitude
  space; reachable bytes are 105..247, so the 0xFF poison decodes to +inf and is
  outside the reachable set.

## Discriminating negative controls
Each mutant perturbs only the host model, never the test.

| Mutant | Injected fault | Result |
|---|---|---|
| 0 | none | passes |
| 1 | scale byte off by one | caught: row 0 col 0 stock c1347935 operand c1b47935 |
| 2 | projection reads the next group's scale | caught: stock c1347935 operand c17bb8cb |
| 3 | operand producer also writes the stock plane | caught by the untouched assertion |
| 4 | operand projection reads the stock plane | caught: stock c1347935 operand ffff0000 |
| 5 | scale bytes written to reversed group slots | caught: stock c1347935 operand bfa85bd9 |
| 6 | operand producer does not reject nonfinite | caught by `check_device_error == HM_ENGINE_E_HIP` |
| 8 | rejected plane uses scale byte 0 instead of 105 | caught by the `== 105` assertion |

## What the patch does not cover
- The forward routing decision `tile.launch(cnt,true) == cnt`. A padded forward
  shape keeps the stock producer and the stock projection, so it is not an
  operand case; driving it needs `apply_engram`, whose BF16 output would hide
  the FP32 differences this test compares.
- A masked-row scale read cannot change a live output, because each output
  element uses only its own row's scale and masked rows are not stored. The
  0xFF poison therefore catches a broken activation mask, a broken K-group mask
  and any reject, but not a masked-row scale read that only touches discarded
  rows. A read past the plane itself is undefined behaviour and is not
  detectable from the host.
- Device numerics. Every result above is a host model of the two code paths I
  read; the differential itself is what proves the candidate on hardware.

## Blocker and next step
Nothing is blocked. The coordinator alone cross-compiles and runs
`HALOMESH_TEST_GPU=1 ./runtime_tests`; the added test needs about 108 MiB of
device memory and reads about 0.5 GiB of weights in total, so it should add well
under a second. If any shape differs, the printed first mismatch is the finding
and must not be relaxed.
