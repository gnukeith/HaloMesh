# PLAN — d06 device differential tests for the Engram operand plane

Lane: permanent, focused tests only. One minimal unified patch on
`pinned/d05/candidate/runtime/tests/test_runtime.cpp`. No production edits, no
[Local workflow details omitted.]

## Current full path and cost
Engram projection at the fixed shape rows<=256, k=2048, n=25600:
producer `ops::dequant_engram_rows` writes a BF16 row, then every output tile of
`hm_fp8_ue8m0_gemm_wmma_bf16` repeats peak -> activation_scale -> round_e4m3 on
the same 32-value group (200..3200 times per row). The candidate replaces that
with `ops::dequant_engram_operand_rows` (rounded codes + one scale byte per
group) plus `hm_engram_operand_projection`, which selects gemv / small1 /
small2 / gemm64 / gemm128 from the row count.

## Work this lane removes
The candidate's own test (`test_engram_pipeline`) compares the specialization
with itself: one `apply_engram` run with `pingpong=false` against one with
`pingpong=true`. Both runs take the operand branch, so a wrong scale byte, a
wrong kernel choice or a wrong masking rule passes silently. This lane removes
that blind spot by adding a differential whose expected values come from the
native stock path only.

## Assumptions
1. Stock producer + stock projection is the oracle; the operand path is the
   subject. Nothing from `hip/engram_operand.hpp` may appear in an expectation.
2. Both paths launch on one stream, so `check_device_error` orders them.
3. Row counts 1,2,16,17,32,33,64,65,100,256 cross every kernel boundary in
   `operand_kernel` (gemv, small1, small2, gemm64, gemm128) and every tile
   padding boundary (16/32/64 rows).
4. `fetch_activation` and the gemm fetch mask row>=m and group>=blocks, so
   0xFF poison in the padding region of both planes is never read by a correct
   kernel and is read by a broken one.

## Conditional opportunity and counterargument
If the operand path is bit-exact, the differential is permanent regression
cover and the specialization is free to ship on numerics. Counterargument: the
producer computes the group peak per 8-value strip with the 1e-4 floor applied
per strip, while the consumer reduces four lanes after flooring; those agree
only for finite inputs, so the nonfinite case must be tested as a status
differential rather than assumed.

## Minimal disproof
One shape, one fixture: stock `(dequant_engram_rows, hm_fp8_ue8m0_gemm_wmma_bf16)`
versus operand `(dequant_engram_operand_rows, hm_engram_operand_projection)`,
bitwise float compare over rows*25600 outputs, plus `check_device_error` after
each launch. A single wrong scale byte or a wrong kernel for one row count
fails it.

## Exactness
Bitwise equality of the FP32 outputs (`__builtin_bit_cast` on both sides), no
tolerance, no checksum, no sampling. Reject cases compare status only, because
outputs after a device reject are undefined by contract.

## Independent validation
The coordinator alone cross-compiles and runs on device. Locally I host-test
the new fixture generator and the new call bindings against host stubs that
mirror the pinned declarations, and I re-derive every constant the test
asserts. The stub compile proves syntax, types and argument counts only.

## Future isolated hardware protocol
Run `HALOMESH_TEST_GPU=1 ./runtime_tests` on one node, one rank, taskset to one
core. The added test allocates about 108 MiB of device memory and reads about
0.5 GiB of weights in total, so it is a sub-second addition.

## Retention and fallback experiment
Keep the test permanently; it is the only differential for this specialization.
Fallback if a shape fails: the failure is the finding, not a reason to relax the
comparison. Record the first differing index and the two bit patterns.
