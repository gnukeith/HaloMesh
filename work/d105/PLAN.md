# D05 blind review plan

Inputs pinned at /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/d05:
- manifest.sha256 19156dadde299901d835aa68ceede0b1de2edf813b0ae1c71f4340248badf4fe (verified)
- candidate.patch 6ab49d04d09f4839f49d3726f57015e44e20f2a8e249944acad71151e30093ed (verified)
- base/ and candidate/ trees, manifest `sha256sum -c` clean.

Claim to falsify: for every unpadded (launch == cnt) Engram chunk of 1..256 rows,
the producer k_dequant_engram_operand + hm_engram_operand_projection (gemv /
small1 / small2 / gemm64 / gemm128) is bit-identical to k_dequant_engram +
hm_fp8_ue8m0_gemv_bf16/gemm_wmma_bf16 at m=cnt, n=25600, k=2048, with identical
dispatch (grid, block, LDS), masking, guard/error paths, and only bounded byte
growth.

Host differential (`diff.cpp`, g++ -O2, includes production formats.hpp and
engram_operand.hpp):
1. Exhaustive 65536 BF16 scale-byte roundtrip and producer/small/gemm strip-peak
   equivalence, including NaN/Inf mixes (directed + random).
2. Exhaustive per-element round_e4m3 code + FP16 widen equality over reachable
   sx bytes.
3. Dispatch table for m=1..256 vs stock linear/launch_gemm/launch_gemv rules;
   launch==cnt operand eligibility over all ProjectionSlice shapes used by
   apply_engram.
4. Staging differential per kernel: build operand plane from synthetic BF16
   rows, run stock and operand staging for every thread/lane/group/tile shape
   (swizzle included), compare bits of LDS strips/scale/Fragment/Group.
   Negative controls: swapped scale index, strip order, dropped floor.
5. Static workspace/scrub/prefix/graph pointers check.

Report: findings with file:line, exact repro, disposition, gaps.
