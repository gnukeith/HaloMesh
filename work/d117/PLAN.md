# D117 plan: fix Engram operand test false green

## Scope and inputs
[Local workflow details omitted.]
- Sole writable destination: `work/d117/` in this isolated worktree.
- Pinned input: `cycle/pinned/d07` with manifest
  `f678b9e72260988874d67d2d7409cab974051efcc930cb47d6a4dbfa25a6f143`
  (verified with `sha256sum -c manifest.sha256`, 127 files under candidate).
- Own only incremental permanent changes to `runtime/tests/test_runtime.cpp`
  against the D07 candidate. No engine, kernel, header, or build edits.
[Local workflow details omitted.]
  device, node access, or global writes. Fixture executes host C++ only.

## Current path and cost
- D07 adds a native Engram operand plane: the producer rounds each 32-value
  group once and stores rounded BF16 values plus one biased-exponent scale byte
  per group; `hm_engram_operand_projection` skips the stock activation
  conversion for unpadded projections (`rows <= 256`).
- `test_engram_operand_differential` checks finite parity across row counts,
  a guarded live ticket, invalid guard zeroing, nonfinite rejection, and two
  status bounds.
- False green: the guarded live-ticket call reuses planes left by the earlier
  direct loop with the same payload, so a no-write producer still compares
  equal. The nonfinite block combines FP8 NaN and scale overflow in one row and
  only checks the combined status at rows=1; it does not isolate width 8 from
  width 16, does not check masked output tails, and does not cover all
  projection argument guards.

## Work to remove / fix
- Poison both operand planes (`operand`, `operand_scale`) and the stock plane
  before every guarded live ticket.
- Use distinct payloads on successive live tickets at the CP decode widths 1
  and 16, exercising both `DecodeState::engram[0]` and `engram[1]`.
- Test stale (2), zero (0), and failure (`HM_RDMA_SIGNAL_ERROR`) guards on both
  widths and the second descriptor layer, checking stock and operand paths
  separately against poisoned planes and the floor scale byte 105.
- Isolate FP8 NaN, scale-byte NaN, and bf16 overflow to inf at both peak widths
  (rows=1 uses 8-value strips, rows=16 uses 16-value halves), including the
  NaN-in-half scale case where the half-peak width changes the stored scale
  (116 for width 8, 105 for width 16) and finite code.
- Check projection output tails past live rows and producer plane padding stay
  poisoned. Check every guard in `hm_engram_operand_projection`: invalid or
  misaligned context error word, null/unaligned operand, null scale, null or
  unaligned weight data, null weight scales, null or unaligned output, rows 0,
  rows 257, and rows `UINT32_MAX`, with output untouched and device error clear.
- Keep existing finite row sweep, bitwise parity, error clearing, stream destroy,
  and all existing helpers/checks; no tolerance changes.

## Assumptions and exactness
- Stock `hm_fp8_ue8m0_gemm_wmma_bf16` is the reference; expected finite values
  come only from stock producer plus stock projection, never operand helpers.
- Width 8: gemv (rows=1) and gemm64/128 (rows>=33) reject per 8-value strip.
  Width 16: small_gemm (rows=2..32) rejects per 16-value half. Finite groups
  agree; the rejected NaN half-peak case exposes the width choice.
- Invalid guard floor byte is 105 (`activation_scale(1e-4f)`).
- No tolerance changes: all differential comparisons remain exact bitwise.

[Local workflow details omitted.]
- Correctness ceiling for this test is mutation detection: zero surviving
  false-green mutants for the guarded live path and both peak widths. This is
  a test-lane task, not a speed claim; no GPU timing or speedup is asserted.

## Minimal disproof and native fixture
- Build a bounded native C++ fixture that extracts the actual new test body
  (and the D07 original body for the false-green control) from the source text
  and runs it against CPU stubs emulating the stock producer, operand producer,
  and both projections with exact host arithmetic (`hip/formats.hpp`,
  `hip/engram_operand.hpp`).
- Mutants: `no-write` makes the guarded valid-ticket producer a no-op (the old
  false green); `wrong-width` flips half-peak width in the operand producer.
- Expected: original D07 body passes under `no-write`; new body passes under
  `none` and fails under each mutant. Fixture is bounded, one job on core 3,
  under 800 MiB, and hardware-free.

## Independent validation and GPU limit
- Static patch check: apply incremental unified `-p1` patch to a clean D07
  candidate copy with `patch -p1`.
- No HIP compile or device run is allowed here. Any GPU-only behavior remains
  unexecuted; the fixture validates test logic and mutation detection only.

## Future isolated hardware protocol
- On a separate dev build machine, apply the patch to D07 candidate, build
  `runtime_tests` for gfx1151, and run
  `HALOMESH_TEST_GPU=1 runtime_tests` on a single assigned device, checking
  exact statuses and bitwise parity; do not run on compute nodes or claim
  performance from this test.

## Retention and fallback
- Retention: permanent test changes only; no engine behavior change, no
  production path, no new dependencies.
- Fallback: if a hardware-only expectation conflicts with the actual D07
  implementation, keep the failure evidence and report the exact assertion;
  do not weaken parity, poison, or width checks to make it pass.
