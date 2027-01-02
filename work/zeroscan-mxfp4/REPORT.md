# Zero-scan compact-metadata MXFP4 routed-expert kernel (gfx1151, M=4)

Status: provisional developer-side CPU verification kit (CPU 4, hard 512 MiB AS, 90 s CPU,
nice 19, core=0). Zero GPU/HIP compilation, zero model bytes, zero desktop/network access,
no tracked repository edits. No tok/s or silicon timing claim.

## Verdict

1. The design replaces `group-310`'s per-CTA leader election and slot/chunk scan with one
   bounded 1-wave compaction kernel per MoE layer and a 40-entry compact routing table.
   W1 and W2 launch strictly over `grid=(ceil(N/4), 1, U)` with `block=128` (4 waves/CTA,
   one output row per wave). Source has no leader-election `global_load_b32 + vmcnt(0)`
   loop and no chunk-scan `s_load_b32 + lgkmcnt(0)` loop.
2. CPU verification passes **85/85 checks** under both `g++ 16.2.1` and `clang++ 23.1.8`
   with byte-identical output (`ZSCAN_COMPILER_PARITY PASS`): 0-bitdiff parity on
   `mid/slot/out` against `observed.hpp` primitives and the LD320/group-310 host reference
   across `U in {10,25,31,36,40}`, rank 0/1/2 shards, duplicate experts in different token
   slot positions, full real-shape FNV pins, `e=0xFF`/NaN/overflow/signed-zero/padding/OOB
   edge cases, and 3 killed negative controls. Mock HIP syntax passes with 0 warnings and
   the no-FP64 source check passes. No device execution occurred here.
3. On the canonical fixture route `make_route_ids(U,4,10)`, the exact model shows
   `group-310` crosses `1.000x` dynamic wave-instructions vs clean `4x M1` at `U=27`
   (`0.996x` at U=27, `1.027x` at U=28; route-386 Monte-Carlo first crosses at U=27 with
   `1.004x`). Under the primary zeroscan emission budget the new kernel **never crosses
   `1.000x` in `U=10..40`**: worst point is U=40 at `0.881x` clean 4x M1 (`696,032,960` vs
   `789,748,416` inst/layer), `0.721x` LD320 4x M1 fused arm, `0.622x` group-310. New
   crossover is therefore eliminated (`> 40`) for M=4, top_k=10; conservative emission
   sensitivity puts it at U=39 (body c1=80, prologue=340), U=37 (body 84), or U=33
   (body 93), still above group-310's 27.
4. Leader-election loads drop from `0.83M..3.07M/layer` (group-310) to zero; chunk-scan
   `s_load` waits drop from `1.57M..6.30M/layer` (204.0M/36L at U=36) to zero. Zeroscan
   K-loop `vmcnt(0)` waits are `11.52M..18.43M` vs `27.65M` clean 4x M1 and
   `14.65M..30.72M` group-310. Total routed launches are 4/layer (compact, W1, W2,
   combine), i.e. 144/36L vs 108 group-310 and 432 for 4x M1.

## Design

Files in `work/zeroscan-mxfp4/`:

- `zeroscan_mxfp4_spec.hpp`: ABI, compact table, shared host/device primitives, validators,
  compaction, and host emulation.
- `zeroscan_mxfp4_gfx1151.hip`: wave32 kernels (`zeroscan_compact_kernel`,
  `zeroscan_w1_kernel`, `zeroscan_w2_kernel`, `zeroscan_combine_kernel`), host launch
  helpers, and a `-DZEROSCAN_BUILD_PROBE` tiny hardware probe main.
- `test_zeroscan_mxfp4.cpp`: parity/edge/negative-control suite and exact dynamic model.
- `mock_hip/hip/hip_runtime.h`: minimal host-syntax HIP mock for clang syntax checks.
- `run.sh`: CPU 4 bounded replay (g++ and clang++ tests, compiler output diff, mock syntax,
  no-FP64 check).

### Compact routing table

Logical entry: `{uint16_t expert_id, uint8_t token_mask, uint8_t slot_indices[4]}` (7 B
payload). It is stored in an 8-byte aligned `CompactRouteEntry` with one explicit zero
`reserved` pad byte so each entry is one aligned 64-bit load. 40 entries = **320 B total**
(280 B logical payload, 10 x 32 B sectors). This is close to the 280 B target and avoids
unaligned 7-byte loads in the device path.

- `expert_id` is valid in `0..num_experts-1` (`num_experts <= 0xFFFE`); `0xFFFF` is the
  inactive sentinel. Trailing sentinel entries allow a fixed `grid.z=40` launch when host
  does not know `U`; sentinel CTAs exit before reading panels.
- `token_mask` bits 0..M-1 select active tokens; `slot_indices[m]` is the top_k slot index
  for that token. Entries are in deterministic first-occurrence order over the flattened
  `(m, slot)` sequence, so outputs and slot writes are deterministic.
- The representation encodes at most one slot per token for a given expert. Real top-k
  selects distinct experts per token. A same-token duplicate is rejected fail-closed with
  `kErrRouteDuplicate` (first occurrence retained); OOB expert ids set `kErrExpertOob`;
  invalid dims set `kErrInvalidDim`.
- Compaction is a single CTA x 32-thread (1 wave32) kernel; lane 0 runs a bounded
  `O(M*top_k*U) <= 1600`-iteration loop over at most 40 selections. Host and device share
  the exact same `compact_route_table_impl` code. No atomics/radix/sort needed for
  determinism.

### W1/W2 kernels

- Launch contract: `grid=(ceil(N/4), 1, U)` (or any `grid.z <= 40` with trailing sentinels),
  `block=128` (4 waves, one output row `row=blockIdx.x*4+wave`). Every CTA owns exactly
  one compact entry `blockIdx.z`; there are no non-leader CTAs and no early-exit CTAs when
  `grid.z=U`.
- Prologue validates block/grid dims, pointer alignment (act/mid/out 4 B, panels 16 B,
  route table 8 B, err_flag 4 B if non-null), `M in 1..4`, `N % 16 == 0`, `K % 32 == 0`,
  `top_k in 1..10`, `num_experts in 1..0xFFFE`, clamp finite and >0 for W1, table entry
  reserved/mask/slot bounds and expert bounds. Invalid cases set the sticky error bitmask.
- Active token count `C = 1..4` is evaluated once in the prologue; a switch calls a
  compile-time specialized K loop (`zeroscan_k_loop<C, FuseRelu2>`). No runtime-indexed
  local arrays exist (zero-spill design target); accumulators are scalar `acc0..acc3`.
- Per K block: one E8M0 scale load (`global_load_d16_u8`), one 4-B panel data word load
  from the row's aligned 16-B word using `row + 4*(lane>>3)`, one decode shared across all
  C active tokens, then per active token one x load, finite check, and strict FMA.
  Bit-exact arithmetic uses the same primitives as LD310/observed: GGML split-half nibble
  order, OCP E2M1 + doubled E8M0 scale, strict noncontracted FMA over `g` ascending,
  16/8/4/2/1 tree adds, and `relu2(x,16)` = `z=16*tanh(x/16); (z>0)?z*z:0`.
- W1 writes `mid[(m*top_k+slot)*N+row]` after relu2; W2 reads
  `mid[(m*top_k+slot)*K+kcol]` and writes `slot_partial[(m*top_k+slot)*N+row]` without
  relu2. Combine is the exact LD310/lanetree slot-order 0..top_k-1 strict mul-then-add
  kernel, skipping `-1` padding and flagging finite/OOB errors.
- Padding/OOB slots are not written by W1/W2 and are never read by W2/combine; the host
  reference and test buffers are zero-initialized (matching the LD320 oracle convention).
- Host U note: launching strictly with `grid.z=U` requires the caller to know `U` (for
  example host-owned routing metadata or a host router, as in the synthetic benchmark
  harnesses). A device-only compaction kernel cannot change a host launch grid without a
  host sync. The kernel therefore also accepts `grid.z=40` with trailing sentinels, which
  costs only bounded early-exit prologues and zero panel loads; this is not a silent
  fallback and no host sync is inserted here.
- Four launches per MoE layer: compact, W1, W2, combine. Combine grid is
  `(ceil(N_w2/128), M, 1)` with block 128.

### Zero spills / no FP64 / mock-HIP

No FP64 or `double` appears in the spec or `.hip` (`ZSCAN_FP64_CHECK PASS`). Device code
has no local arrays with dynamic indices and no shared memory. Mock syntax compiles cleanly
with `-D__HIPCC__ -Imock_hip -Wall -Wextra -Wpedantic -Wshadow -Werror` both with and
without `-DZEROSCAN_BUILD_PROBE`. Actual VGPR/scratch/LDS counts are unverified because
hipcc/GPU compilation was forbidden in this run; the `.s` static disproof gate is in
Section 4.

## CPU verification

Replay:

```
STUDY_ROOT=<study-root> CPU_ID=4 bash work/zeroscan-mxfp4/run.sh
```

Observed run on this dev machine: g++ test `6.4 s / 147,600 kB max RSS`, clang++ test
`6.4 s / 147,528 kB max RSS`, full run ~16 s wall under `prlimit --as=536870912 --core=0
--cpu=90 -- taskset -c 4 nice -n 19`. Final lines:

```
ZSCAN_FP64_CHECK PASS
ZSCAN_M1X4_FUSED inst=965403456 k_vld=36864000 leader_ld=708480 scan_sld=1574400 vmwait=28356480 lgkmwait=1889280 bytes=156672000
ZSCAN_CROSSOVER group310_last_le_M1_U=27 zeroscan_last_le_M1_U=40 zeroscan_U40_ratio_x1000=881 zeroscan_U40_vs_M1F_x1000=721
ZSCAN_TEST checks=85 fails=0 verdict=PASS
ZSCAN_COMPILER_PARITY PASS
ZSCAN_MOCK_HIP_SYNTAX PASS
== ZSCAN_RUN PASS
```

Coverage (85 checks):

- `observed.hpp` primitives: all 4096 `(E8M0, nibble)` decode pairs bit-equal; direct
  `decode_mxfp4_block_32` parity for representative scales and raw blocks; e=0xFF rejected
  by observed and canonical qNaN in spec; e=254 nibble 7 overflow rejected; nibble 0/8
  canonical +0; tree reduce 16,8,4,2,1 parity on 64 random/subnormal vectors; relu2 bit
  parity on finite edge values plus NaN/invalid-clamp fail-closed and -0 output +0.
- `clang++` TU includes the real `research128/obl/full-a/observed.hpp` via
  `-DZEROSCAN_OBSERVED_DIRECT`. The `g++` TU uses a line-cited verbatim transcription of
  observed.hpp:272-326 because g++ 16.2 needs ~640 MiB VA to parse full observed.hpp and
  failed under the required 512 MiB `prlimit --as` cap (measured 170-214 MiB RSS before
  virtual-memory exhaustion). Both binaries produce byte-identical test output.
- LD320/group-310 reference: `run_fused_host` and `run_3d_host` bitdiff 0 on `mid/slot/out`
  for rank 0/1/2 shard-scaled geometry (real `n_rank=2400/2400/2368`, W2 blocks `75/75/74`)
  across `U in {10,25,31,36,40}`; full real geometry FNV pins reproduced exactly:
  rank0 U36 `c3c11cada1e30fcc`, rank2 U36 `3de993692c7b2c97`, rank0 U25
  `6e54f7daec26cf68`, plus full mid/slot/out parity against `run_fused_host`.
- Duplicate experts in different token slot positions: compact entry fields
  (`token_mask=0xF`, slots `{3,7,0,9}` for one expert; `{5,0}` across tokens 1/3 for
  another) and full layer parity against both LD320 oracles on crafted 40-slot route.
- Edge cases: W1 and W2 `e=0xFF`, NaN input, `e=0xFE` nibble-7 overflow, signed-zero
  activations and combine weights, nibble-8 zero weight, partial padding, all padding,
  OOB expert, invalid clamp, same-token duplicate fail-closed, sentinel trailing entries
  with `U` loop scanning fixed 40 equivalent to exact U.
- Negative controls killed: mutated slot order (diff > 0), dropped token mask bit
  (diff > 0), wrong lane-tree order on 1.0 + 2^-24 + 2^-24 witness (standard output
  differs bitwise from [8,16,4,2,1] reduction).
- Launch/dim/alignment validators: misaligned act/route/out/table pointers, nulls,
  bad block/grid, dims `M=0/5`, `N%16`, `K%32`, `top_k=0/11`, `num_experts=0/65535`,
  clamp NaN/0, malformed entries (reserved/mask/slot/sentinel) all fail closed.

Not verified here: no hipcc compile, `.s` parse, GPU execution, or timing. Host emulation
and device kernels share the same spec primitives and compaction code, and mock syntax
checks the `.hip`; the CPU suite cannot prove device compiler scheduling or hardware
instruction selection.

## Dynamic wave-instruction and memory-wait model

All numbers are per routed layer, rank 0/1 geometry (`n_rank=2400`, `n_w2=1536`,
`k_w1=1536`, top_k=10, M=4, 40 slots), exact integers from the test model. They include
W1, W2, combine (125,376 wave-insts/layer for all schedules), and zeroscan compact
(7,424 upper bound); route-386 published totals exclude combine.

Definitions:

- **4x M1 clean (`m1_*`)**: four independent M=1 calls using the clean 3D per-slot kernel
  (12 launches/layer, 40 expert passes). Its wave-instruction and wait counts equal the
  route-386 parsed 3D M=4 baseline; `m1_inst=789,748,416` including combine
  (`789,623,040` without combine, matching route-386 `789.62M`). `m1_kvld` is K-loop
  vector loads (`4/block`), `m1_vmw` is K-loop `vmcnt(0)` waits (`3/block`), `m1_lgw` is
  reduction `lgkmcnt(0)` waits.
- **4x M1 fused (`m1f_*`)**: literal LD320 `m1x4` arm, 4 calls of `group-310` fused
  W1/W2/combine at M=1/top_k=10 (12 launches, 40 expert passes, no sharing), modeled from
  the same parsed group-310 block constants: constant
  `m1f_inst=965,403,456`, `m1f_kvld=36,864,000`, `leader_ld=708,480`,
  `scan_sld=1,574,400`, `vmwait=28,356,480`, `lgkmwait=1,889,280`,
  `bytes=156,672,000` (40 passes, 0% byte saving). This arm is itself 1.222x the clean
  3D instructions because the fused owner/scan code runs with total_items=10 per call.
- **group-310 (`g310_*`)**: M=4 fused owner-CTA, 3 launches/layer, exact parsed route-386
  block constants (K body 93/100/106/114 for c=1..4; prologue 208/209; leader iter 15
  inst + 1 `global_load_b32` + 1 `vmcnt(0)`; scan miss 25 inst + 1 `s_load_b32` +
  1 `lgkmcnt(0)`, hit extra 12; owner setup 93/50; reduction 100/31; combine parsed
  125,376). Formulas validated against route-386 observed.txt published MC expectations
  (U=25/31/36/40) within ±5M/layer (0.6%) due to their rounded c/lead values; U=40
  matches exactly. Table uses the exact canonical fixture route `make_route_ids(U,4,10)`
  so all three schedules see the same multiplicities and leader order.
- **zeroscan (`zs_*`)**: 4 launches/layer. Source emission budget: K body per block
  c=1..4 = `{69, 76, 83, 90}` inst, K-loop vector loads `{3,4,5,6}` (`2+c`: scale, panel
  word, c x loads), K-loop `vmcnt(0)` `{2,3,4,5}` (`1+c`). Derivation: parsed 3D body 80
  minus 11 instructions of the divergent `load_panel_word_for_lane` b96/b32/exec-mask
  sequence = 69 for c=1; each extra active token adds 7 instructions (x load, wait, FMA,
  finite check, pointer increment), matching the parsed group-310 c1->c2 marginal. Prologue
  budget 300 inst/wave (parsed 3D prologue 251/252 plus compact-entry/mask/slot validation;
  conservative). Reduction uses parsed 3D counts 108/39 per active output (40 outputs/row
  total); combine 125,376; compact 7,424 upper bound. `zs_kvld` is K-loop layout loads;
  `zs_metald` is one 8-B entry load per wave (prologue O(1), counted in `zs_lgw`, not a
  scan loop). No per-block metadata loads.

### Wave-instructions across U=10..40 (exact)

| U | c1,c2,c3,c4 | 4xM1 clean inst | 4xM1 fused inst | group-310 inst | zeroscan inst | ZS/M1clean | ZS/M1fused | ZS/g310 | byte save% |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0,0,0,10 | 789,748,416 | 965,403,456 | 363,742,656 | 232,064,960 | 0.294x | 0.240x | 0.638x | 75.00 |
| 11 | 0,0,4,7 | 789,748,416 | 965,403,456 | 387,166,656 | 247,530,560 | 0.313x | 0.256x | 0.639x | 72.50 |
| 12 | 0,0,8,4 | 789,748,416 | 965,403,456 | 411,299,136 | 262,996,160 | 0.333x | 0.272x | 0.639x | 70.00 |
| 13 | 0,0,12,1 | 789,748,416 | 965,403,456 | 436,140,096 | 278,461,760 | 0.353x | 0.288x | 0.638x | 67.50 |
| 14 | 0,2,12,0 | 789,748,416 | 965,403,456 | 460,958,016 | 293,927,360 | 0.372x | 0.304x | 0.638x | 65.00 |
| 15 | 0,5,10,0 | 789,748,416 | 965,403,456 | 485,823,456 | 309,392,960 | 0.392x | 0.320x | 0.637x | 62.50 |
| 16 | 0,8,8,0 | 789,748,416 | 965,403,456 | 511,043,136 | 324,858,560 | 0.411x | 0.337x | 0.636x | 60.00 |
| 17 | 0,11,6,0 | 789,748,416 | 965,403,456 | 536,617,056 | 340,324,160 | 0.431x | 0.353x | 0.634x | 57.50 |
| 18 | 0,14,4,0 | 789,748,416 | 965,403,456 | 562,545,216 | 355,789,760 | 0.451x | 0.369x | 0.632x | 55.00 |
| 19 | 0,17,2,0 | 789,748,416 | 965,403,456 | 588,827,616 | 371,255,360 | 0.470x | 0.385x | 0.630x | 52.50 |
| 20 | 0,20,0,0 | 789,748,416 | 965,403,456 | 615,464,256 | 386,720,960 | 0.490x | 0.401x | 0.628x | 50.00 |
| 21 | 2,19,0,0 | 789,748,416 | 965,403,456 | 639,514,656 | 402,186,560 | 0.509x | 0.417x | 0.629x | 47.50 |
| 22 | 4,18,0,0 | 789,748,416 | 965,403,456 | 663,683,136 | 417,652,160 | 0.529x | 0.433x | 0.629x | 45.00 |
| 23 | 6,17,0,0 | 789,748,416 | 965,403,456 | 687,969,696 | 433,117,760 | 0.548x | 0.449x | 0.630x | 42.50 |
| 24 | 8,16,0,0 | 789,748,416 | 965,403,456 | 712,374,336 | 448,583,360 | 0.568x | 0.465x | 0.630x | 40.00 |
| 25 | 10,15,0,0 | 789,748,416 | 965,403,456 | 736,897,056 | 464,048,960 | 0.588x | 0.481x | 0.630x | 37.50 |
| 26 | 12,14,0,0 | 789,748,416 | 965,403,456 | 761,537,856 | 479,514,560 | 0.607x | 0.497x | 0.630x | 35.00 |
| 27 | 14,13,0,0 | 789,748,416 | 965,403,456 | 786,296,736 | 494,980,160 | 0.627x | 0.513x | 0.630x | 32.50 |
| 28 | 16,12,0,0 | 789,748,416 | 965,403,456 | 811,173,696 | 510,445,760 | 0.646x | 0.529x | 0.629x | 30.00 |
| 29 | 18,11,0,0 | 789,748,416 | 965,403,456 | 836,168,736 | 525,911,360 | 0.666x | 0.545x | 0.629x | 27.50 |
| 30 | 20,10,0,0 | 789,748,416 | 965,403,456 | 861,281,856 | 541,376,960 | 0.686x | 0.561x | 0.629x | 25.00 |
| 31 | 22,9,0,0 | 789,748,416 | 965,403,456 | 886,513,056 | 556,842,560 | 0.705x | 0.577x | 0.628x | 22.50 |
| 32 | 24,8,0,0 | 789,748,416 | 965,403,456 | 911,862,336 | 572,308,160 | 0.725x | 0.593x | 0.628x | 20.00 |
| 33 | 26,7,0,0 | 789,748,416 | 965,403,456 | 937,329,696 | 587,773,760 | 0.744x | 0.609x | 0.627x | 17.50 |
| 34 | 28,6,0,0 | 789,748,416 | 965,403,456 | 962,915,136 | 603,239,360 | 0.764x | 0.625x | 0.626x | 15.00 |
| 35 | 30,5,0,0 | 789,748,416 | 965,403,456 | 988,618,656 | 618,704,960 | 0.783x | 0.641x | 0.626x | 12.50 |
| 36 | 32,4,0,0 | 789,748,416 | 965,403,456 | 1,014,440,256 | 634,170,560 | 0.803x | 0.657x | 0.625x | 10.00 |
| 37 | 34,3,0,0 | 789,748,416 | 965,403,456 | 1,040,379,936 | 649,636,160 | 0.823x | 0.673x | 0.624x | 7.50 |
| 38 | 36,2,0,0 | 789,748,416 | 965,403,456 | 1,066,437,696 | 665,101,760 | 0.842x | 0.689x | 0.624x | 5.00 |
| 39 | 38,1,0,0 | 789,748,416 | 965,403,456 | 1,092,613,536 | 680,567,360 | 0.862x | 0.705x | 0.623x | 2.50 |
| 40 | 40,0,0,0 | 789,748,416 | 965,403,456 | 1,118,907,456 | 696,032,960 | 0.881x | 0.721x | 0.622x | 0.00 |

### Memory loads across U=10..40 (exact, per layer)

`leader_ld`: group-310 leader-election `global_load_b32`; `scan_sld`: group-310 chunk-scan
`s_load_b32`; `kvld`: routed K-loop vector loads (scale/word/x); `metaload`: zeroscan
prologue entry loads (`U*(2400+1536)`), O(1) per wave, not a scan loop.

| U | M1/3D k_vld | group-310 k_vld | group-310 leader_ld | group-310 scan_sld | zeroscan k_vld | zeroscan meta_ld |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 36,864,000 | 16,128,000 | 826,560 | 1,574,400 | 13,824,000 | 39,360 |
| 11 | 36,864,000 | 16,819,200 | 846,240 | 1,731,840 | 14,284,800 | 43,296 |
| 12 | 36,864,000 | 17,510,400 | 913,152 | 1,889,280 | 14,745,600 | 47,232 |
| 13 | 36,864,000 | 18,201,600 | 1,027,296 | 2,046,720 | 15,206,400 | 51,168 |
| 14 | 36,864,000 | 18,892,800 | 1,078,464 | 2,204,160 | 15,667,200 | 55,104 |
| 15 | 36,864,000 | 19,584,000 | 1,102,080 | 2,361,600 | 16,128,000 | 59,040 |
| 16 | 36,864,000 | 20,275,200 | 1,149,312 | 2,519,040 | 16,588,800 | 62,976 |
| 17 | 36,864,000 | 20,966,400 | 1,220,160 | 2,676,480 | 17,049,600 | 66,912 |
| 18 | 36,864,000 | 21,657,600 | 1,314,624 | 2,833,920 | 17,510,400 | 70,848 |
| 19 | 36,864,000 | 22,348,800 | 1,432,704 | 2,991,360 | 17,971,200 | 74,784 |
| 20 | 36,864,000 | 23,040,000 | 1,574,400 | 3,148,800 | 18,432,000 | 78,720 |
| 21 | 36,864,000 | 23,731,200 | 1,574,400 | 3,306,240 | 18,892,800 | 82,656 |
| 22 | 36,864,000 | 24,422,400 | 1,582,272 | 3,463,680 | 19,353,600 | 86,592 |
| 23 | 36,864,000 | 25,113,600 | 1,598,016 | 3,621,120 | 19,814,400 | 90,528 |
| 24 | 36,864,000 | 25,804,800 | 1,621,632 | 3,778,560 | 20,275,200 | 94,464 |
| 25 | 36,864,000 | 26,496,000 | 1,653,120 | 3,936,000 | 20,736,000 | 98,400 |
| 26 | 36,864,000 | 27,187,200 | 1,692,480 | 4,093,440 | 21,196,800 | 102,336 |
| 27 | 36,864,000 | 27,878,400 | 1,739,712 | 4,250,880 | 21,657,600 | 106,272 |
| 28 | 36,864,000 | 28,569,600 | 1,794,816 | 4,408,320 | 22,118,400 | 110,208 |
| 29 | 36,864,000 | 29,260,800 | 1,857,792 | 4,565,760 | 22,579,200 | 114,144 |
| 30 | 36,864,000 | 29,952,000 | 1,928,640 | 4,723,200 | 23,040,000 | 118,080 |
| 31 | 36,864,000 | 30,643,200 | 2,007,360 | 4,880,640 | 23,500,800 | 122,016 |
| 32 | 36,864,000 | 31,334,400 | 2,093,952 | 5,038,080 | 23,961,600 | 125,952 |
| 33 | 36,864,000 | 32,025,600 | 2,188,416 | 5,195,520 | 24,422,400 | 129,888 |
| 34 | 36,864,000 | 32,716,800 | 2,290,752 | 5,352,960 | 24,883,200 | 133,824 |
| 35 | 36,864,000 | 33,408,000 | 2,400,960 | 5,510,400 | 25,344,000 | 137,760 |
| 36 | 36,864,000 | 34,099,200 | 2,519,040 | 5,667,840 | 25,804,800 | 141,696 |
| 37 | 36,864,000 | 34,790,400 | 2,644,992 | 5,825,280 | 26,265,600 | 145,632 |
| 38 | 36,864,000 | 35,481,600 | 2,778,816 | 5,982,720 | 26,726,400 | 149,568 |
| 39 | 36,864,000 | 36,172,800 | 2,920,512 | 6,140,160 | 27,187,200 | 153,504 |
| 40 | 36,864,000 | 36,864,000 | 3,070,080 | 6,297,600 | 27,648,000 | 157,440 |

### Memory waits across U=10..40 (exact, per layer)

`vmcnt0` is K-loop wait count (group-310 includes leader-election waits; clean 4x M1 is
`3` per block; zeroscan is `1+c` per block and zero leader waits). `lgkmcnt0` is reduction
waits plus scan waits for group-310; zeroscan includes only reduction plus O(1) prologue
entry-load waits.

| U | M1/3D vmcnt0 | group-310 vmcnt0 | zeroscan vmcnt0 | M1/3D lgkmcnt0 | group-310 lgkmcnt0 | zeroscan lgkmcnt0 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 27,648,000 | 14,650,560 | 11,520,000 | 314,880 | 1,889,280 | 354,240 |
| 11 | 27,648,000 | 15,131,040 | 11,750,400 | 314,880 | 2,046,720 | 358,176 |
| 12 | 27,648,000 | 15,658,752 | 11,980,800 | 314,880 | 2,204,160 | 362,112 |
| 13 | 27,648,000 | 16,233,696 | 12,211,200 | 314,880 | 2,361,600 | 366,048 |
| 14 | 27,648,000 | 16,745,664 | 12,441,600 | 314,880 | 2,519,040 | 369,984 |
| 15 | 27,648,000 | 17,230,080 | 12,672,000 | 314,880 | 2,676,480 | 373,920 |
| 16 | 27,648,000 | 17,738,112 | 12,902,400 | 314,880 | 2,833,920 | 377,856 |
| 17 | 27,648,000 | 18,269,760 | 13,132,800 | 314,880 | 2,991,360 | 381,792 |
| 18 | 27,648,000 | 18,825,024 | 13,363,200 | 314,880 | 3,148,800 | 385,728 |
| 19 | 27,648,000 | 19,403,904 | 13,593,600 | 314,880 | 3,306,240 | 389,664 |
| 20 | 27,648,000 | 20,006,400 | 13,824,000 | 314,880 | 3,463,680 | 393,600 |
| 21 | 27,648,000 | 20,467,200 | 14,054,400 | 314,880 | 3,621,120 | 397,536 |
| 22 | 27,648,000 | 20,935,872 | 14,284,800 | 314,880 | 3,778,560 | 401,472 |
| 23 | 27,648,000 | 21,412,416 | 14,515,200 | 314,880 | 3,936,000 | 405,408 |
| 24 | 27,648,000 | 21,896,832 | 14,745,600 | 314,880 | 4,093,440 | 409,344 |
| 25 | 27,648,000 | 22,389,120 | 14,976,000 | 314,880 | 4,250,880 | 413,280 |
| 26 | 27,648,000 | 22,889,280 | 15,206,400 | 314,880 | 4,408,320 | 417,216 |
| 27 | 27,648,000 | 23,397,312 | 15,436,800 | 314,880 | 4,565,760 | 421,152 |
| 28 | 27,648,000 | 23,913,216 | 15,667,200 | 314,880 | 4,723,200 | 425,088 |
| 29 | 27,648,000 | 24,436,992 | 15,897,600 | 314,880 | 4,880,640 | 429,024 |
| 30 | 27,648,000 | 24,968,640 | 16,128,000 | 314,880 | 5,038,080 | 432,960 |
| 31 | 27,648,000 | 25,508,160 | 16,358,400 | 314,880 | 5,195,520 | 436,896 |
| 32 | 27,648,000 | 26,055,552 | 16,588,800 | 314,880 | 5,352,960 | 440,832 |
| 33 | 27,648,000 | 26,610,816 | 16,819,200 | 314,880 | 5,510,400 | 444,768 |
| 34 | 27,648,000 | 27,173,952 | 17,049,600 | 314,880 | 5,667,840 | 448,704 |
| 35 | 27,648,000 | 27,744,960 | 17,280,000 | 314,880 | 5,825,280 | 452,640 |
| 36 | 27,648,000 | 28,323,840 | 17,510,400 | 314,880 | 5,982,720 | 456,576 |
| 37 | 27,648,000 | 28,910,592 | 17,740,800 | 314,880 | 6,140,160 | 460,512 |
| 38 | 27,648,000 | 29,505,216 | 17,971,200 | 314,880 | 6,297,600 | 464,448 |
| 39 | 27,648,000 | 30,107,712 | 18,201,600 | 314,880 | 6,455,040 | 468,384 |
| 40 | 27,648,000 | 30,718,080 | 18,432,000 | 314,880 | 6,612,480 | 472,320 |

### Crossover, sensitivity, and measured 36-layer window

- Group-310 crossover vs clean 4x M1: route-386 Monte-Carlo first exceeds 1.000x at U=27
  (0.972x at U=26, 1.004x at U=27); canonical fixture route in this test has 0.996x at
  U=27 and 1.027x at U=28. Same crossover window (27/28).
- Zeroscan crossover vs clean 4x M1: none in U=10..40; last `<= 1.000x` at U=40
  (`0.881x`), so the new crossover is `> 40` (eliminated inside the 40-selection M=4
  window). vs literal LD320 4x M1 fused arm: max ratio is `0.721x` at U=40; vs group-310
  max ratio is `0.639x` at U=12 and `0.622x` at U=40.
- Sensitivity (test prints each): body c1=69/pro=300 -> last <=1 at U=40 (0.881x at U=40);
  body 76/pro=300 -> U=40 (0.963x); body 80/pro=340 -> U=39 (1.018x at U=40); body
  84/pro=340 -> U=37 (1.064x at U=40); body 93/pro=340 -> U=33 (1.169x at U=40);
  body 93/pro=300 -> U=33 (1.161x at U=40). Even a group-310-sized K body without scans
  keeps the crossover above 27; the primary and realistic body budgets keep it beyond 40.
- Measured 36-layer average window (19 layers U=31 + 17 layers U=32 = 1133/1440):
  clean 4x M1 `28,430,942,976` inst, group-310 `32,345,407,776` (`1.138x` clean),
  zeroscan `20,309,247,360` (`0.714x` clean, `0.628x` group-310). Route-386 published 36L
  MC totals are 28.426G vs 32.593G (`1.147x`); the small delta is exact canonical fixture
  multiplicities/leader order vs their random expectation plus combine inclusion.
- Launch counts per 36-layer pass: 4x M1 clean/fused 432 (12/layer), group-310 108
  (3/layer), zeroscan 144 (4/layer: compact + W1 + W2 + combine). At 5 us/launch,
  zeroscan adds 0.18 ms vs group-310 while removing 1,202,457,600 B of weight reads
  (21.3% at measured U) and 12.5G+ wave-instructions; group-310's launch floor remains
  far below lanetree-297 grouped (2,374 launches).

## Smallest hardware disproof test on gfx1151

Build only on the dev/build host, never on a compute node. Two levels; the first needs no
GPU run.

1. **Static `.s` disproof (one hipcc cross-build)**:
   ```
   hipcc -O3 -std=c++20 --offload-arch=gfx1151 -ffp-contract=off -fno-fast-math \
     --save-temps -I work/zeroscan-mxfp4 -o zeroscan_probe \
     -DZEROSCAN_BUILD_PROBE work/zeroscan-mxfp4/zeroscan_mxfp4_gfx1151.hip
   ```
   Disproofs:
   - Any `ScratchSize != 0`, LDS/local-memory spill, `v_f64`/FP64 instruction, wave64
     execution, or `zeroscan_w1/w2` occupancy below target (audit target 16 waves/EU).
   - Any leader-election `global_load_b32 + vmcnt(0)` loop or chunk-scan
     `s_load_b32 + lgkmcnt(0)` loop in `zeroscan_w1/w2`; metadata entry reads must be O(1)
     prologue only (one 8-B entry load per wave or per CTA).
   - K-loop counts outside the declared budget: c=1..4 body `{69,76,83,90}` inst/block,
     `{3,4,5,6}` vector loads, `{2,3,4,5}` `vmcnt(0)`; prologue ~300 inst/wave. If compiled
     body c1 >= 80 with prologue >= 340, U=40 ratio exceeds 1.000x (crossover moves to 39 or
     lower); body c1 >= 84 moves crossover to <= 37; if compiled body c1 >= 93 with
     prologue >= 300, crossover moves to <= 33. Any prologue `s_load` loop or extra
     per-block wait falsifies the wait model directly.
2. **Smallest device execution disproof (one tiny 4-launch probe)**:
   Build with `-DZEROSCAN_BUILD_PROBE` (above) and run `./zeroscan_probe` on gfx1151.
   It uses synthetic panels only (M=4, top_k=10, U=E=36, k_w1=64, n_w1=96, n_w2=48) and
   runs compact -> W1 -> W2 -> combine, comparing device table/mid/slot/out against the
   host reference shared-primitive emulation. It prints
   `ZSCAN_PROBE ... verdict=PASS/FAIL`.
   Disproof if exit != 0, `verdict=FAIL`, `count_d != 36`, `err_d != 0`, `err_h != 0`,
   or any of `table_diff`, `mid_diff`, `slot_diff`, `out_diff` is nonzero, or
   `fnv_h != fnv_d`. Also disproof if a fixed `grid.z=40` sentinel launch produces
   different bits or reads panels in sentinel CTAs, or if rank2 (74/75 blocks) is slower
   than rank 0/1 by >2% under the same fixture and clocks.
3. **Throughput/model disproof on gfx1151**: warm up >=2 and measure >=8 interleaved
   rounds at U=25/31/36/40. If zeroscan U=36 dynamic wave-instructions (parsed from `.s`)
   exceed clean 4x M1 `789,748,416` or group-310, or actual median event time at U=36 is
   not faster than clean 4x M1 despite 0.803x wave-instructions and 10% fewer logical
   bytes, the source emission model or instruction-bound diagnosis is disproved for that
   hardware.

## Limits and replay

- No hipcc, GPU, or `.s` static count was produced in this run. Zeroscan body/prologue
  numbers are a source emission model anchored to parsed 3D/group-310 block counts and
  must be confirmed by Section 4 static check.
- `mid/slot` padding (`-1`) and OOB slots are not written by W1/W2 and never read by
  combine; tests zero-initialize buffers to compare bitwise with LD320 oracle zero-init.
- Host emulation shares primitives and compaction with `.hip`, but cannot prove device
  compiler scheduling, spill-free codegen, or `tanhf` hardware bit identity for arbitrary
  inputs; the probe covers real-shape synthetic FNV/bitwise parity on device.
- The compact table is 320 B (280 B payload) because entries are 8-B aligned; a packed
  7-B layout would save 40 B at the cost of unaligned loads.
- Replay: `STUDY_ROOT=<study-root> CPU_ID=4 bash work/zeroscan-mxfp4/run.sh`.
