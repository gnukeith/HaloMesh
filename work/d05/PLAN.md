# D05 plan: minimal cumulative operand-plane patch versus reference-v8

Scope: work/d05 only. Inputs: review/cycle/d04 (read-only) and
review/reference-v8/kernels (read-only). No HIP build, no device, no network,
no commits, no subtasks. CPU 9, one job, 512 MiB, scratch < 180 MiB.

## Current full path and cost (from source, not measured)
apply_engram (forward.cpp:394) walks the Engram rows in chunks of
kEngramChunkRows = 256. Each chunk runs the producer
k_dequant_engram (runtime_ops.hip:731) into eng_embed, then one projection
hm_fp8_ue8m0_gemm_wmma_bf16(m=cnt, n=25600, k=2048, FP32 out).
The projection kernels re-derive, per 32-value activation group,
peak -> activation_scale -> round_e4m3. That work depends on no output column,
yet it repeats once per output-column tile:
gemv 3200 blocks (n/8), small_gemm 1600 (n/16), gemm Cols=64 400 (n/64),
Cols=128 200 (n/128). Bytes read per group are 64 B either way.

## Work to remove
1. The repeated conversion: the producer stores the rounded operand once
   (65 B/group: 32 BF16 codes + 1 biased exponent byte).
2. The duplicate write: when the operand path is selected, eng_embed is not
   read by anyone, so the producer does not write it. Producer write volume
   stays 4096 B/row plus 64 B/row of scale bytes.
3. D04's 34 extra operand-consuming GPU specialisations (16 GEMV + 18
   GEMM/small_gemm, counted at every launch_gemv/launch_gemm instantiation in
   linear.hip) and its extra kernel argument on every stock kernel. Only five
   specialisations are reachable from the sole caller.
4. D04's unused packed arm (operand_pack_code, operand_escape_word,
   operand_unpack_code, operand_unpack_x4, OperandGroup) and its unused
   operand_expand_one.

## Assumptions
- The operand path is taken only when tile.launch(cnt,true) == cnt, so
  m = cnt is 1..256 and n, k are fixed. Rows above 64 need cnt >= original.
- Producer and projection share one stream and one device_error word
  (ops::set_ctx sets g_stream/g_err from e.stream/e.device_error).
- A hand-built Engine (test_runtime.cpp:test_engram_pipeline) allocates only
  eng_embed and eng_kv_bf16, so the two planes are added there explicitly.

## Conditional end-to-end opportunity, and the counterargument
Opportunity: remove 200x-3200x repeated activation conversion per Engram row.
Counterargument: the projection is weight-bandwidth bound, the conversion is
ALU work hidden under weight loads, and the operand read is 65 B/group against
64 B/group. There is no axis win in 65 vs 64 bytes and none is claimed. A
hardware A/B is required before any speed statement.

## Minimal disproof
- Any input where the operand path's codes or scale byte differ from the stock
  conversion for gemv (m=1), small_gemm (m<=32) or gemm (m>32).
- Any row count where the operand kernel choice differs from the stock
  launch_gemv/launch_gemm choice.
- Any row count or masked lane that reads outside the operand plane.
- Any eng_embed reader inside the operand window.

## Exactness
Bit-identical operand codes, bit-identical group scale, identical reject
behaviour on the same device_error word, identical masked-lane results.
Pre-expanded operand only (zero consumer arithmetic); packed arm removed.

## Independent validation
host/extract.py copies the shipped text byte for byte and writes a manifest of
source SHA-256, range and extracted SHA-256. host/diff.cpp compiles that text
on the CPU and compares it against the stock text extracted the same way from
reference-v8. Negative controls must all be detected.

## Future isolated hardware protocol (coordinator owns the cross-build)
Offline hipcc build for gfx1151, then a fixed-payload A/B of the Engram
projection: same rows, same weights, compare device_error, FP32 output bits,
and TTFT/decode. Only L6/L7 qualifies.

## Retention and fallback experiment
The stock path is untouched and still serves launch != cnt, the allgather
branch, and every non-Engram caller. If the gate fails, the operand path is
deleted and nothing else changes.

## Outcome and one deviation from this plan
The plan's "Exactness" section claimed bit-identical results for all three
shapes. The host differential found one input class where that is not
reachable with a single operand plane: a 32-value group that holds a NaN in one
8-value strip beside a larger magnitude in the other strip of the same
16-value half. Stock gemv/gemm hide the NaN inside its own strip; stock
small_gemm hides the whole half. The producer stores the gemv/gemm value.
Every such group is rejected with HM_NONFINITE by both paths, and no group
without a NaN diverges (host/diff.cpp S10, 400000 groups). The alternative —
a second code plane for small_gemm — costs 1 MiB more scratch, twice the
producer stores and an extra kernel argument on two specialisations, to make a
rejected row's discarded output bit-identical. That trade was not taken; see
REPORT.md for the decision and the evidence.
