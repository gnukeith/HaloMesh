# D09 blind review PLAN — Engram operand precomputation

Inputs (read-only): pinned/d09 manifest (digest f50d1527...), patch eeb841d5..., replay verified 0 diff.
Scope: whole 10-file diff + adjacent callers/consumers; CPU-only differential and adverse controls under work/d122 only.

## Mechanism / claimed win
Producer `k_dequant_engram_operand` (runtime_ops.hip:768) converts payload row -> bf16 v, computes group scale over active width
(16-value half for small_gemm rows 2..32; 8-value strips then 32-lane max for gemv rows=1 and gemm rows>32), stores
round_e4m3(v)*inv as bf16 code + exponent byte. Projection operand kernel loads codes+scale and skips per-output-tile peak/round.
Stock projection repeats conversion 200..3200 tiles/row. Entry cost +1 byte/32 values read; producer extra ALU/shuffles.

## Falsifiable checks (CPU)
1. Bitwise scale byte roundtrip over every positive bf16 peak (finite + inf), range 105..247.
2. For every rows 1..256 and randomized + adversarial rows: producer codes[2048], scales[64], reject flag == stock
   projection conversion (same width/kernel) codes/scales/reject bit-for-bit; covers 5 dispatch classes + masked rows.
3. Kernel scale/data index simulation for all rows: every live (row,64 groups) read from xs[row*64+g], every masked
   row/group uses floor 105 without reading xs; every tile writes every live row; no out-of-range index.
4. Output/dot parity smoke: identical codes/scales -> identical fp32 accumulation order for gemv/small/gemm paths.
5. Adverse mutations: no-write scale/code/padding? wrong width, wrong scale index/row stride must all be caught.
6. Compile/run shipped test_engram_operand_arm.cpp at ARM=0 and ARM=1 with g++ (host).
7. Source trace: default OFF, CMake flag propagation, workspace/prefix/lifetime, ticket/error paths, padded/mixed rows.

## Assumptions / counters
- Valid caller: workspace planes/rows<=256, producer+projection same rows launch, internal CP guard/ticket pair.
- Synthetic-only: direct projection with arbitrary bytes/scale (no validation; internal API), missing weights + NaN delta.
- If any code/scale/reject differs on valid input or any index masks wrong, verdict blocked with counterexample.
