# D117 report: fix Engram operand test false green

## Result
Incremental patch `test_runtime.patch` changes only
`runtime/tests/test_runtime.cpp` against the D07 candidate. It fixes the
guarded live-ticket false green and expands the native Engram operand test
without changing any engine code, existing tolerances, or the finite bitwise
differential.

The old guarded test called the operand producer after the direct loop had
already populated both operand planes from the same payload, so a producer
that wrote nothing could pass. The new test poisons the stock plane and both
operand planes before every live ticket, alternates two distinct payloads on
successive tickets, exercises CP rows 1 and 16 and both
`DecodeState::engram[0]` and `engram[1]` layers, and prepares and projects the
stock path separately every time. It keeps the previous rows=17 guarded path
as an additional layer-1 ticket.

## Changes in test_runtime.cpp
- Direct finite loop (`rows` 1,2,16,17,32,33,64,65,100,256): keeps exact
  bitwise stock vs operand comparison, poisons all three planes and both
  output buffers per iteration, verifies producer padding and output tails
  past live rows stay poisoned (`0xffff`/`0xff`/`0xa5a5a5a5`), and verifies
  the stock path does not touch operand planes and the operand path does not
  touch the stock plane.
- Live guarded tickets: rows 1 and 16, layers 0 and 1, alternating payloads
  `A,B,A,B,A`, plus rows=17 layer 1. Each ticket runs the stock producer and
  projection on its own poisoned plane, poisons both operand planes
  immediately before the operand call, checks status, bitwise parity, output
  tail, plane padding, and untouched stock plane.
- Invalid guards: zero (`0`), stale (`2`), and failure
  (`HM_RDMA_SIGNAL_ERROR`) on rows 1 and 16 with layers 0 and 1. Stock and
  operand producers must reject separately (`HM_ENGINE_E_HIP`); stock writes
  zero rows, operand writes zero values plus floor scale byte 105, padding
  stays poisoned, and both projections are compared separately after error
  reset.
- Nonfinite and overflow isolation at both peak widths, rows=1 (gemv, 8-value
  strips) and rows=16 (small_gemm, 16-value halves): separate FP8 NaN code
  127, UE8M0 255 NaN scale, FP8 448 times 2^127 overflow to bf16 inf, and the
  NaN-half-peak case. Stock producer status (clear), stock projection status
  (reject), operand producer status (reject with scale/code check), and
  operand projection status (reject) are checked independently.
  - NaN-half-peak expectation: width 8 keeps 0.21875, scale byte 116, code
    `0x43e0`; width 16 collapses the half to the 1e-4 floor, scale byte 105,
    code `0x4960`.
  - Overflow expectation: scale byte 247, code `0x7f80`.
- Projection bounds contract: all guards in
  `hm_engram_operand_projection` are exercised separately (null and misaligned
  context error word, null and unaligned operand, null scale, null and
  unaligned weight data, null weight scales, null and unaligned output, rows
  0, rows 257, rows `UINT32_MAX`). Each must return `HM_INVALID_ARGUMENT`,
  leave the device error clear, and leave the sentinel-filled output buffer
  untouched.
- No tolerance change; all differential checks remain exact bitwise.

## Verification
Pinned input integrity:
```
cd cycle/pinned/d07
sha256sum -c manifest.sha256 --quiet
=> MANIFEST_OK
```
Manifest file hash:
`f678b9e72260988874d67d2d7409cab974051efcc930cb47d6a4dbfa25a6f143`.
Candidate test_runtime.cpp before patch:
`7ef9bca6a25cbc2679ea50a518f1c6fe1d1f6483d273d0a60e1f367b43a3dd24`.
Patched test_runtime.cpp after exact apply:
`6ce61fe9938c776923ee9374dc967c8be9b70ead6e40efcd93c6b084d5cc8705`.

Exact patch apply check on a clean copy of `cycle/pinned/d07/candidate`:
```
patch -p1 --dry-run --fuzz=0 < work/d117/test_runtime.patch
patch -p1 --fuzz=0 < work/d117/test_runtime.patch
diff -q runtime/tests/test_runtime.cpp <patched scratch>
=> APPLY_EXACT
```
Patch hash:
`d957a7feb9767febc4429951e617861ad48f5ea73230ee865300ad0c585273bd`
Only `runtime/tests/test_runtime.cpp` is touched (367-line unified diff).

Native CPU fixture (`work/d117/fixture/`), one job on CPU 3, virtual memory
limit 819200 KiB, file size limit 16384, host `g++` only, no HIP build:
```
taskset -c 3 bash -c 'ulimit -v 819200; ulimit -f 16384; \
  ./fixture/run_fixture.sh <d07/candidate> <patched test_runtime.cpp> <outdir>'
extracted old=8036 bytes new=18696 bytes
OK body=old mutant=none rc=0 want=0
PASS body=old mutant=none
OK body=old mutant=no-write rc=0 want=0
PASS body=old mutant=no-write
OK body=old mutant=wrong-width rc=0 want=0
PASS body=old mutant=wrong-width
OK body=new mutant=none rc=0 want=0
PASS body=new mutant=none
OK body=new mutant=no-write rc=1 want=1
.../extracted.inc:325: CHECK failed: check_device_error(e) == HM_ENGINE_OK
OK body=new mutant=wrong-width rc=1 want=1
nan half peak rows=1: scale byte 105 want 116
.../extracted.inc:415: CHECK failed: false
```
- Old body passes all three mutants, reproducing the old false green for both
  guarded no-write and wrong peak width.
- New body passes the unmutated model and fails the no-write mutant at the
  poisoned live guarded path (after `project_operand`, because the poison
  forces a nonfinite projection result) and fails the wrong-width mutant at
  the NaN-half-peak scale assertion (105 vs expected 116).
- Fixture new/none timing under the limits: elapsed 0.35 s, max RSS 213336 KiB.
- Host `clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror` on the fixture
  (including extracted real test bodies) succeeded.

Fixture hashes:
- `fixture/cpu_fixture.cpp`: `71673ccccb97844dc4a2dba83e3ee59bc28c6c1c17a0fedbdc6c6ed705ef6ae0`
- `fixture/extract.py`: `7afe77f9077853561588777270f8b96b7641bf01ee2724d6ad4c3fbef9a44177`
- `fixture/run_fixture.sh`: `51869030080ec5e96c39b75428182bfab397e5255f25336816bf8639889f2b02`

## Limitations and residual risk
- The patched test is GPU/HIP-only (`gpu_tests()` gate, HIP kernels and
  device pointers). No HIP build, GPU device, or hardware run is allowed in
  this assignment, so the new test body was not executed on a GPU. Any
  statement about actual gfx1151 kernel numerics, status behavior, or timing
  remains GPU-only and unverified here.
- The CPU fixture validates test logic, extraction, poisoning, mutation
  detection, and status/bounds assertions using host math from the candidate
  headers and deterministic surrogate projection outputs. It is not a model
  of WMMA accumulation or GPU launch behavior, and it is not a substitute for
  the device test run.
- Expected literals (105/116, 0x43e0/0x4960, 247/0x7f80) follow the stock
  producer and stock projection formulas in `hip/formats.hpp` and the active
  width rules in `hip/engram_operand.hpp`; a real GPU divergence in those
  formulas would surface as a test failure and must be investigated, not
  hidden by loosening checks.
- No performance, speedup, parity-on-hardware, review, or readiness claim is
  made. This is a test-lane patch only.
