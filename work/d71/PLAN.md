# D71 plan — routed W13/W2 WMMA vs scalar tails on gfx1151

## Current full path / cost (read-only inspection)
- `reference-v8/kernels/hip/linear.hip`: routed MoE prefill is `hm_moe_grouped_prefill` ->
  `launch_grouped` -> `grouped_project<First=false/true, Shared=false>` -> `grouped_tile`.
  Shapes in the engine: input `k=5120`, routed hidden `p.hidden=768`, `kMoeInter=2304`,
  `kExperts=384`, topk 6, `kAttnBatchRows` bounded chunking, `grouped_min=65`.
- `expert_rows(m, experts)` selects fixed `Rows` = 16 if `6m <= 16E`, 32 if `6m < 32E`,
  else 64. For E=384: Rows=16 for m<=1024, Rows=32 for 1025..2047, Rows=64 for m>=2048.
- Routed U2 (`hm_scales2` codes) forces `Panel::padded`: `Tile<bn>` for weights and
  `ActTile` for activations. Routed W13: First=true, bn=64, projections=2, columns=1
  (Rows<=32, `split_first`) or 2 (Rows=64 phased). Routed W2: First=false, bn=128 with
  columns=1/2 (Rows<=32) or bn=64 with columns=2 (Rows=64).
- Each K32 group is decoded from 16 packed MXFP4 bytes into 32 BF16 values in LDS, read
  back twice by both half-waves (official gfx11 A/B fragments replicate lanes 0-15 in
  16-31), two 16x16x16 BF16 WMMAs per K32, then `rintf` and FP32 scale FMA at the K32
  boundary (`grouped_dot`/`grouped_columns2`). Test `test_v16.cpp::grouped_rounding`
  records empirical gfx1151 WMMA low-bit drift and a BF16 midpoint regression, which is
  why `rintf` exists.
- `Rows<65` uses the scalar FP4 `fdot2` paths (`hm_moe_persistent_fast` for m<=8,
  `hm_moe_decode_dedup` for m<=64); grouped W13/W2 above uses BF16 WMMA.
- Mapped to the 4 SIMD/WGP, 16 waves/SIMD, 1536-VGPR/SIMD, 24-VGPR granule, 128 KiB
  physical LDS (64 KiB addressable/WG, 1 KiB granularity) on gfx1151 (primary sources
  listed in REPORT.md): every routed grouped block is 8 waves, so 3 resident WGs need
  <=240 VGPR and <=128KiB/3 = 43,690.67 B LDS.

## Work to remove
- Padded weight `Tile<bn>` scale padding (`+32 B` per panel) where a scale-XOR layout
  (`CompactTile`) removes it without arithmetic change.
- The `Rows=32` LDS overrun: W2 43,776 B (3x = 131,328 > 131,072 by 256 B) and W13
  44,416 B (3x = 133,248 > 131,072 by 2,176 B).
- If retained, W13 Rows=32 `peaks[8][16]` (512 B) is dead after the K loop and can
  overlay dead `a`/weight LDS instead of being separate; `ActTile` has 32 B padding
  per panel that needs a bank-conflict check before removal.
- Secondary candidate (not primary): duplicate half-wave fragment reads
  (`BfTile::get` loads 2x16B per lane per fragment in both halves), addressed upstream
  by kyojin `mpw_frag_x16` / gufo `kShareActivations` / reference-v8's own
  `small_gemm` `other_half` pattern; reported with finite-precision countercase.

## Assumptions
- Primary hardware facts from AMD RDNA3.5 ISA guide (VGPR blocks 24 for 1536-VGPR SIMD,
  max 256 VGPR, LDS 64 KiB addressable/128 KiB physical per WGP, WMMA A/B replication),
  ROCm GPU specs gfx1151 (LDS 128 KiB, VGPR file 768 KiB, 40 CUs), LLVM
  `GCNFeatures.td` (`1536-physical-vgprs`, granule 24), `AMDGPUBaseInfo.cpp`
  (64 KiB addressable / 128 KiB physical, occupancy rounding), and GPUOpen occupancy
  deck (4 SIMD/WGP, 16 wave slots/SIMD).
- No target build/GPU/measurement is performed here; occupancy claims are arithmetic
  under these documented limits, and actual register count of the reference kernels is
  unverified until a target build/ISA readback.
- WMMA lane/cell maps and `CompactTile` bank behavior are verified by a standalone CPU
  model, not by executing upstream snapshots or device code.

## Conditional end-to-end opportunity and counterargument
- Opportunity (lossless, no block-size/compression change): remove padded LDS waste and
  alias dead `peaks` so Rows=32 W2 and W13 fit 3 resident 8-wave workgroups per WGP
  instead of 2 (W2 needs only 128 B saved via CompactTile; W13 needs 768 B via
  CompactTile + ActTile padding removal + peaks overlay). If the compiled kernel is
  <=240 VGPR, this restores 6 waves/SIMD vs 4 (50% more resident waves) on the active
  mid-size prefill range (m=1025..2047 for E=384). No arithmetic changes, so exactness
  and greedy/sampled semantics are untouched.
- Counterargument: (a) occupancy is not throughput; LDS bank conflicts or extra
  barriers/aliasing sync can erase the gain; (b) if the actual VGPR allocation is
  241..256, aligned to 264, occupancy stays at 2 WGs/WGP and the LDS fix alone cannot
  help; (c) if Rows=32 is a narrow batch interval or the engine rarely lands there,
  end-to-end impact is bounded; (d) W13 Rows=32 needs all three savings, and removing
  ActTile padding may disturb banks if not verified.
- Secondary counterargument for half-wave fragment sharing: permuting K in only the
  upper half relies on an empirical gfx1151 behavior that conflicts with the ISA's
  "replicated lanes 0-15 into 16-31" wording; under a finite-precision FP32 model,
  swapping K order in odd-row dot products can change accumulation rounding. The safe
  variant needs per-half normalization or an explicit device bit-parity gate.

## Minimal disproof
- CPU arithmetic checking exact byte counts and bank maps:
  - If W2 Rows=32 with `CompactTile<128,4>` is not <= 43,690 B, or W13 Rows=32 after
    the three savings is not <= 43,690 B, the occupancy claim is false.
  - If `weight_scale_row<4>(c, slot)` collides in banks for scale writes or reads where
    `Tile` padding did not, CompactTile is not a free swap.
  - If the VGPR granule arithmetic does not put 241..256 VGPR at 5 waves/SIMD, the
    register cliff claim is false.
- Numerical CPU test: exhaustively map `fp4_bf16<IntegerDot=true/false>` and
  `round_e4m3` over all finite codes; compare ideal integer dot vs `rintf` recovery and
  a finite-precision sequential dot; if products are not exact integers or `rintf`
  fails, the exactness argument breaks. Also model gfx1151 vs gfx12/CDNA lane maps;
  wrong map must fail.

## Exactness
- Primary transformation (CompactTile scale XOR, padding removal, peaks overlay) only
  changes LDS addresses and lifetime; it must be bitwise identical to the padded layout
  for every scale and weight access. CPU test proves permutation equality and bank maps.
- No change to weight bytes, quantization, FP32/BF16 order, `rintf`, or output types.
- If half-wave sharing is ever tried, do not accept k-swapped upper-half results without
  a device parity test against the current kernel over adversarial finite values; keep
  the existing replicated layout as fallback.

## Independent validation
- Read-only reviewer with a separate blind CPU check and verdict on the artifact; no
  self-approval. No global edits/commits.
- Future isolated hardware protocol (not run here): compile a private copy with
  TARGET_GPU_ARCH=gfx1151 on dev host, dump `.hsaco`/LLVM ISA and record VGPR/LDS/scratch
  per grouped W13/W2 instantiation; run correctness parity (`test_v9`, `test_v16`
  grouped_rounding, U2 parity) then interleaved 5+ run benchmarks at m=1024/1536/2048
  with exact outputs, checking the actual occupancy via ROCProfiler/RGP or timing
  response; include a no-op control and a padded-layout control.

## Retention and fallback experiment
- Keep patch behind a compile-time or benchmark-only `Panel` selection if hardware data
  is not yet available; default fallback is existing padded `Tile` path. Retention gate:
  bitwise output equality on all grouped tests + measurable win on m in Rows=32 range
  with no Rows=16/64 regression and no VGPR spill. If the compiler allocates >240 VGPR,
  report the cliff and hold the change pending register-pressure reduction; do not
  claim occupancy win.

## Amendment after primary-source and CPU-model check (same session)
- **Initial LDS target was wrong.** RDNA3.5 ISA §3.3.4 and LLVM
  `AMDGPU::getLDSAllocGranule` / `AMDGPUSubtarget.cpp` show LDS is allocated in
  1024-byte units per workgroup (LLVM PR #219495/#224852 fixed occupancy to use
  this). For 3 resident WGs in 128 KiB/WGP, `3*ceil(L/1024) <= 128` requires
  `L <= 42 KiB = 43,008 B`, not 43,690 B.
- Corrected gaps: routed W13 Rows=32 is 44,416 B (1,408 B over 43,008); W2
  Rows=32 is 43,776 B (768 B over 43,008).
- CPU model `test_d71.cpp` disproves the initial padding/peaks-only plan:
  - W13 Rows=32: CompactTile (-256 B) + ActTile padding (-128 B) + peaks overlay
    (-512 B) = 43,520 B -> still 43 KiB -> still 2 WGs/WGP.
  - W2 Rows=32: CompactTile (-128 B) + ActTile padding (-128 B) = 43,520 B ->
    still 43 KiB -> still 2 WGs/WGP.
- **Primary transformation pivoted** to the gfx11 address-space/counter coupling
  found in the RDNA3.5 ISA and kyojin `mpw2x`: table-loaded descriptor pointers
  (`expert<Shared>` / `p.routed[id]` -> `w.data`, scale pointers) remain generic
  pointers, so `load<T>`/`memcpy` in `fetch_weight` and activation/scales loads
  compile to FLAT instructions. RDNA3.5 ISA Chapter 11 / §11.1.1 states FLAT
  instructions increment both VMcnt and LGKMcnt and tie up LDS resources, so
  `sync_lds()` and WMMA LDS operand waits (lgkmcnt) can drain the weight prefetch
  and compete with LDS. Actionable exact lever: route verified device-global
  buffers through address_space(1) / global-load intrinsics (never LDS/scratch),
  then verify in a gfx1151 ISA dump; companion experiment: hoist activation loads
  (`linear.hip:1682-1694`) into the pre-compute prefetch window, watching the
  241-VGPR cliff.
- Secondary candidates retained in report with countercases: Rows=32
  `phased_weights` extension for W13 (26,752 B -> 4 LDS WGs if VGPR<=192);
  deletion of weight-scale float tables from LDS (defer decode to use site);
  exact 16-bit power-of-two scale storage (flagged compression-adjacent);
  half-wave fragment sharing/k-swap (finite-precision k-order counterexample).
- All arithmetic and lane-map facts are in `work/d71/test_d71.cpp` / `.out`;
  actual reference VGPR count and FLAT/GLOBAL instruction selection remain
  unverified without a target build, which this task forbids.
