# D183 REPORT — 2-row unmasked HMNL dense W2 (tile64) vs 4-row (tile128)

**Decision:** source + differential CPU harness ready for coordinator cross-build:
`w2_dense2.hip` keeps e224 dense.hip's exact row arithmetic and status bits,
tile64/grid `ceil(N/64)`, 2 rows/lane, no mask arg/load/branch. Parity is L3
host-proven vs BOTH included originals (dense4 + masked sparse2) and scalar
model across 44,029 reported mode-rows, full 1536x7168 G=224 U=1/2, odd
N/K tails, signed zero, rounding witnesses, faults, padding coverage; 14/14
literal mutants killed. No HIP build run here; VGPR number/occupancy final depends
on coordinator cross-build (expected sparse-like: 36..49 range; <=40 = 3 blocks/
CU, 41..64 = 2 blocks/CU, >64 no win).

Reproduce here (core1 lock, no network, ~35 s):
`bash run.sh | tee results.txt`; `python3 counts.py`.
Files: `w2_dense2.hip` (candidate), `dense_orig.hip` (=Q/e224/dense.hip
`d7be937b…`), `reference_orig.hip` (=Q/e224/w2.hip `<224>` sparse
`e1e8fa99…`), `check.cpp`, `mutants.py`, `counts.py`, `run.sh`, `PLAN.md`.

## 1. Candidate contract (same ABI, only grid divisor/row geometry changes)

- Launch block `(256,1,1)`, grid `(ceil(N/64), U, 1)`, dynamic shared 0;
  `__shared__ float partial[8][64]` (2048 B vs 4096 B).
- 8 waves own `g mod 8`; lane `l` owns rows `tile*64+2l` (low nibble of byte),
  `+1` (high nibble). Scale `uint16` at `block+n`; nibble `uint8` at
  `block+ss+j*cs+n/2`; `ss=128 ceil(N/128)`, `cs=128 ceil(N/256)`,
  `stride=ss+32cs`, record `128+G*stride`.
- Per row r=0,1: `p[r][q]`, `q=(j>>1)&3`, j=0..31 ascending, `p` starts +0,
  unconditional `__fmaf_rn` (including ±0 x and padding codes), then
  `v=(p0+p1)+(p2+p3)`, `term=(v*asc)*ws` (`__fmul_rn`, left), `sum=sum+term`
  ascending g per wave (w,w+8,...), finish `v_i=p_i+p_{i+4}`,
  `z=(v0+v2)+(v1+v3)`. Identical reduction tree/order per row to dense4; same
  +0/-0 behavior (unconditional FMA, no skip/preserve branch).
- Validation identical bit tags `{shape1,activity2,scale4,result8}`:
  uniform early shape (`N<=0 || N>1e6 || G<=0 || G>224 || K_live<=32(G-1) ||
  K_live>32G || block !=256x1x1 || grid.x!=ceil64 || grid.y==0 || grid.z!=1`),
  asc (0/negative/inf/NaN/non-power-mantissa), scale byte 255, activity
  (`mag>=inf || (mag!=0 && j>=used)`), nonfinite output reject/no write,
  single `atomicOr` after barrier.
- **Padding coverage exactness:** dense4 validates a 128-row supertile's 128
  scale bytes. Tile pairs cover all 128; when `ceil(N/64)` is odd the final
  low tile sets `pad_sib` and reads the sibling `uint16` at `block+n+64`
  (`[64..127]`), so even N=37 validates the same 128 bytes as dense4
  (sparse2 alone only 64; controls assert dense/cand=4 sparse=0 on row100=255).

## 2. Differential harness (`check.cpp`, stages then emulated barrier)

Includes all three exact bodies + independent scalar table/`ldexp-bits` model;
modes 0..3 flush combinations; compares `uint32` y bits and status on every
output with NaN sentinels around `y`. Coverage in results:
- `sign_case` N=1 G=24: negative-zero witness `0x80000000` (mode 2), all 4 modes.
- Witnesses: p-tree `1+2^-23` (`3f800001`; flat=1), mul-order
  `v=2^40 asc=2^100 ws=2^-100` -> orig err8/sentinel vs swapped finite, finish
  tree `(v0+v2)+(v1+v3)=1+2^-23` vs swapped `1.0`.
- Controls N=65 G=9 K=257 U=2: slot1 0x3f800000 rows, slot0 zero, bounds,
  stale mask (sparse missing/tail bits 2, dense/cand 0), nonzero K-tail 2,
  NaN/±inf x 10, asc 0/-0/-1/1.5=4, NaN/inf asc=12, scale255 low/high/tile1
  row64=12, overflow=8, grid/block/dims shape=1, N=37 padding-sibling scale
  exact (dense/cand4 sparse0), valid-code flip changes y.
- Edges: N=255 a139 pattern all 4 modes; K tails 1..32 N=33; N=31+i i=1..32
  G=11 U=4; N=37/65 G=224.
- Full native: N=1536 G=224 K=7168 U=1, 7 patterns (all live, single bit,
  alternating, p~0.19, masked+force, dead, ends) x 4 modes; U=2 p.19 and
  all-live; N=1535; K=7160 tail; full odd-tail fault.
Results: g++16.2.1 O3 full `PASS cases=15 rows=44029`, clang23.1.8 O3 full
same, clang ASan+UBSan `--quick PASS cases=7 rows=1021`; `PASS all`.
- 14 mutants all killed on quick suite: row_swap, finish_col_swap, p_tree_flat,
  finish_tree_swap, mul_order, drop_tail_j, drop_inf_x, drop_asc_mantissa,
  drop_asc_zero, drop_scale_hi, drop_scale_lo, drop_pad_sib,
  drop_result_check, grid_div128 (see results.txt).

## 3. Changed request issue (counts.py; N=1536,G=224,K=7168,U=1)

| quantity (whole dispatch) | dense4 tile128 | dense2 tile64 | ratio |
|---|---:|---:|---:|
| blocks / warps launched | 12 / 96 | 24 / 192 | 2x |
| nibble wave-LDG | 86,016 b16 (64B/wave) | 172,032 b8 (32B/wave) | 2.00x instr, 1x bytes/sectors |
| scale wave-LDG | 2,688 b32 (128B) | 5,376 b16 (64B) | 2.00x instr, 1x 344,064 B/10,752 sect |
| uniform act LDG (per j) | 86,016 | 172,032 | 2.00x instr/requested bytes (unique same) |
| uniform asc LDG | 2,688 | 5,376 | 2.00x |
| x mag/activity checks | 86,016 | 172,032 | 2.00x |
| weight body | 5,849,088 B /182,784 sect | same | 1x |
| FMAs (wave/scalar) | 344,064 /11,010,048 | same | 1x |
| row-j code decodes | 344,064 | same | 1x |
| post-group add/mul row-ops | 64,512 | same | 1x |
| finish scalar adds / warps | 10,752 /48 | same | 1x |
| LDS write+read | 49,152+49,152 B | same | 1x |
| barriers | 12 | 24 | 2x blocks |
| total LDG if act/asc not hoisted | 177,408 | 354,816 | 2.00x |
| if act/asc hoist s_load | vec 88,704 + scalar 88,704 | vec 177,408 + scalar 177,408 | 2.00x |

Issue lower bounds at 40 CU/80 SIMD32, 1 wave-instr/cyc/SIMD (no stalls):
nibble loads 1,075→2,150 cyc; scale loads 34→67 cyc; FMA issue 4,301 cyc
(both). So request issue doubles, sectors/bytes/FMA/LDS stay equal; memory
wall/time unknown (no device). Full-mask sparse2 has exactly dense2's counts;
sparsity saves only skipped bytes.

## 4. Occupancy assumptions (gfx1151 wave32, block 8 waves = 4/SIMD)

Assume 512 VGPR/SIMD (64 KiB), alloc granule 8, max 16 waves/SIMD/32/CU,
1024 thr/CU, LDS 2 KiB/block (≤8 KiB at 4 blocks, non-limiting):
`alloc=8 ceil(v/8)`, waves/SIMD=`min(16,512/alloc)`, blocks/CU=
`floor(waves/4)` cap4. Breakpoints:
- v 1..32: alloc≤32 →4 blocks (32 w,100%); 33..40: alloc40 →**3 blocks**
  (24 w,75%); 41..48/49..56/57..64: →**2 blocks** (16 w,50%); 65..128:
  →**1 block** (8 w,25%, dense4 108 sits here); >128: <4 waves/SIMD,
  8-wave block cannot fit (launch_bounds(256) must keep ≤128).
Observed references: dense4=108→1 blk; sparse2=36→3 blk; d5=49→2 blk.
dense2 removes sparse's mask/preserve/continue and d5's region/threshold, adds
only `pad_sib`; expected near 36 (≤40→3 blk); if lands 41..64 still 2x
dense4 blocks; cross-build must read `.vgpr_count`/spills/`next_free_sgpr`.

## 5. Minimum ordering (must not be relaxed)

1. Row chains: q=(j/2)&3, j ascending per q; p tree `(p0+p1)+(p2+p3)`;
   term `(v*asc)*ws`; group add ascending g in wave; finish `partial i+i+4`
   then `(v0+v2)+(v1+v3)`. Any reassociation/mul-order swap changes bits
   (witnessed).
2. Workgroup: all 8 waves store partial[8][64], then ONE `__syncthreads()`
   (LDS release/acquire), then first 64 threads finish; no pre-barrier
   divergent return (shape return is block-uniform). `atomicOr` only after
   finish/barrier; 8/8 waves contribute even dead.
3. Grid/slot: no cross-block order dependency; blocks independent, slot
   record `lay+slot*(128+G*stride)`, `y` disjoint `slot*N+n`; grid.y=U.
4. Host/stream: clear status before launch; W1/act/asc/mask/record immutable
   until stream completion; ordered wait then check launch+status before y;
   failure discards batch. pad_sib extra load is per-group, uniform, only
   unpaired last tile.

## 6. Cost/disproof/next

Costs: +2x nibble/scale/act/asc LDG+checks, +12 blocks (24 vs 12) and
barriers, LDS bytes equal; tail N=37 adds 14,336 B requested scale pad reads (64B*224 groups,
only odd block count; N=1536 adds 0). No extra global traffic full shape.
Falsifier: cross-build >64 VGPR (only 1 block win) or any spill; any device y/
status bit drift; or measured dense2 not beating dense4 under matched full
work. Next: coordinator cross-build `w2_dense2.hip` (flags in file), report
vgpr/spill; then paired device test dense4 vs dense2 vs sparse2 full/odd-tail
with matched timing. Evidence: L1 counts + L3 host parity; no hardware claim.
Unknowns: actual VGPR/codegen, real sparsity/cache reuse, L2 hit on duplicated
act/asc, actual wall/overlap fraction f,s,h.
