# D189 REPORT: 2/4-stream W2 panel on whole-expert 224-group packed HMNL v1

**Decision (go/no-go):** **GO for cross-build only** of the four D189 panel
instantiations (`hm_w2_panel224_fast8<2,224,false>`, `<4,224,false>`,
`<2,224,true>`, `<4,224,true>`) on the dev build machine for gfx1151, using the
D168 HMNL v1 record contract and the cross-build gates below. **NO-GO for
device deployment, qualification, or any speed claim** until cross-build
resource diagnostics and device differential/matched A/B pass. Additional
blockers: D174's packet header is not D168-compatible (fixed here); K-shard
75/75/74 is not qualified (changes output bits); S=4 spill/occupancy gate must
be checked in cross-build (retain S=2/A139 if it fails).

**Reproduce:** `cd work/d189 && bash run.sh` (self-locks
`.../review/cycle/limits/4`, `taskset -c 4`; `ulimit -c 0`, file cap <=16384;
temp dir removed). Raw output in `results.txt`.

**Decision / strongest qualified references / hypothesis vs rival:**
- Original: `d174/w2_panel.hip` (`<S,75,Dense>` rank-shard panel, G_MAX=75;
  its host record header is not D168-compatible).
- Strongest qualified whole-expert references: `e224/w2.hip` A139
  `hm_w2_nm_fast8<224>` single-token dispatch (source, 36 VGPR diagnostics),
  `e224/dense.hip` dense W2 control (108 VGPR), `e224/d168_mapper.hpp` HMNL v1
  geometry/validation and conditional G=224 full-record mapping.
- Hypothesis: one whole-expert HMNL record shared by S=2/4 co-resident tokens,
  with one shared scale/nibble load and exact A139 per-token arithmetic, lowers
  weight/scale load expressions, blocks and barriers vs S independent masked
  A139 per-token paths when token masks overlap (or scale saving dominates).
  Rival: independent A139 per-token blocks (grid.y=S batch or S launches) and
  dense panel (`Dense=true`) win at high union density/disjoint full, line
  overfetch, panel wait, or S=4 register/LDS overhead; no speed is claimed here.

**Result:** RC 0, 15.6 s total. Three strict builds (GCC 16.2.1, Clang 23.1.8,
Clang 23.1.8 ASan+UBSan at -O1) each pass **677 cases / 305,638 output rows**
with bit equality `panel == independent A139 per-token control == dense
row-major oracle` across all four modeled FP input/output flush modes where
run. The broken union-mask mutant fails with exit 1 and diagnostic
`FAIL panel vs control N=65 G=9 K=257 S=2 tok=1 row=0 mode=3 want=41100000
got=3f800000`. `count_loads.py` accounting passes. No HIP compiler, device,
hardware, native weights, network, target, or upstream code was executed; all
inputs were read-only (L3 host evidence only).

## Inputs, provenance, and adverse findings

Read-only inputs: `compare-v1/e224` (whole-expert source/diagnostics/cross-build
evidence) and `compare-v1/d174` (2/4-token rank-shard panel + host replay +
price model). Verified hashes from the packets:
`e224/w2.hip e1e8fa99...12760`, `e224/reference.hip c1a786ce...4d069`,
`e224/d168_mapper.hpp 0d752be7...490ec`, `e224/d169_bridge.hpp
8755a4e7...22a1`, `e224/d169_hip.hpp 68a2c30a...1b6`, `e224/dense.hip d7be937b...0081`,
`e224/panels.log f931e6d8...ffc6`, `d174/w2_panel.hip 66a1e54b...0aab`,
`d174/test_w2_panel.cpp 4b30807d...d8807` (full input hashes are in
`e224/manifest.sha256` and `d174/manifest.sha256`).

**Finding 1 - D174 packet header is incompatible with pinned D168 HMNL v1.**
Pinned `e224/d168_mapper.hpp` writes/validates magic bytes `HMNL` (LE
`0x4c4e4d48`, +0), hdrBytes=128 at +6, alignBytes=128 at +8, flags +10, rank
+12, reserved +14, N +16, G +20, K_live +24, reserved +28, body_bytes u64 +32,
scale_stride u64 +40, col_stride u64 +48, block_stride u64 +56, body FNV64
+64, CRC32 of first 120 B at +120 (`d168_mapper.hpp:206-272,347-363`).
`d174/test_w2_panel.cpp:217-232` instead writes magic `0x484d4e4c` ("LNMH"),
rank +6, ranks +8, flags +10, N +12, G +16, K +20, expert +24, body u32 +28,
crc +32, digest +36. D174's record body layout matches HMNL v1 and the kernel
`stage` ignores header fields, so D174 arithmetic parity is unaffected; its
header/preflight is not usable with the D168/E224 execution tile. D189 uses
exact D168 offsets/magic/CRC32/FNV64/padding/roundtrip and includes a negative
control proving a D174-style header is rejected (`R_MAGIC|R_HDR|R_DIMS|R_CRC`).

**Finding 2 - K-sharding is not arithmetic-equivalent.** Pinned
`e224/d168_mapper_test.cpp:1080-1149` witnesses that 75/75/74 shard partials
differ from full-fast8 G=224 bits because each shard uses local `g mod 8` and
local finish order; conditional full-K G=224 replay converges (`:1147-1180`).
D189 therefore instantiates whole-expert G=224 only and uses 224/8=28 groups
per wave (zero idle wave-group slots; rank shards had 5/6 idle slots).

**Finding 3 - D174 price text vs table (corrected accounting).** D174's
rolling-overlap S=4 row shows control 5,068,800 B vs panel 1,958,400 B (saved
3,110,400 B), while its prose says "saving only launch/scale bytes"; the table
is right for per-token masked controls because Σ live columns 6000 > K=2400
(duplicated per-token reads). D189 explicitly separates: savings vs independent
per-token A139 controls (duplicated columns included), savings vs dense panel
(0 nibble saving when read_cols=K), and dense waste. D174's mask-union OR count
`(S-1)*G` per thread also omits the per-column j loop; D189 counts the actual
source expression (`any_need = any_need || need[s]` executed S times per
thread/group/column).

## What was produced / adapted

- `w2_panel_224.hip`: standalone HIP device source only (no build artifacts).
  Whole-expert HMNL v1 record per panel, `S=2/4`, `G_MAX=224`, explicit
  instantiations `<2,224,false>`, `<4,224,false>`, `<2,224,true>`,
  `<4,224,true>`. Per token keeps A139's exact lane mapping (8 waves own `g mod
  8`, lane owns rows `tile*64+2*lane` and `+1`, j=0..31 chains `q=(j/2)%4`,
  tree `(p0+p1)+(p2+p3)`, `((v*asc)*ws)`, LDS `partial[8][64]` per token, finish
  `(v0+v2)+(v1+v3)`), sentinel/status handling, tails, signed-zero and
  preserve-zero semantics. Shared loads: one 16-bit weight-scale load per panel
  group, one weight nibble byte per column gated by
  `any_need = OR_s need_s`, `need_s = live_s || preserve_zero_s`; each token's
  FMA runs iff `need_s` (same as A139), so union only gates the shared load.
  `Dense=true` loads every nullable weight byte unconditionally with identical
  masks/validation/FMA gating. `asc[a]` is loaded once per (s,g) and reused for
  validation and multiply (pinned A139 source textually indexes it twice;
  optimizer CSE aside, panel is 1 source load). One `__syncthreads` per block,
  no host sync/allocation/lock/logging/FP64, strict-FP/wave32 guards.
- `w2_panel_224_union_mutant.hip`: negative control differing from production
  only in the union line: `any_need = any_need || need[s]` ->
  `any_need = any_need || (s == 0 && need[s])` (drops tokens 1..S-1 from the
  shared-load gate). Header comment marks it never shippable.
- `test_d189.cpp`: strict C++ host replay that includes the actual HIP source
  with modeled shared-memory/barrier/atomic status and strict FP wrappers
  (`__fadd_rn/__fmul_rn/__fmaf_rn` -> `fin/fout` flush modes 0..3), an
  independent A139 single-token control, an independent dense row-major oracle,
  and D168 HMNL v1 preflight (wrong-magic version/hdr/align/flags/rank/reserved
  /dims/stride/CRC32/FNV64/padding/odd-row/column-pad/roundtrip checks).
- `count_loads.py`: L1/L2 accounting on generated masks (no weights/timing).
- `run.sh`, `results.txt`, `PLAN.md`, `REPORT.md`, `manifest.sha256`.

## Host test coverage and results (L3 only)

Per build (GCC, Clang, Clang ASan+UBSan), all PASS:

- Whole-expert geometry N=1536 G=224 K=7168: ss=1536, col_bytes=768, cs=768,
  block_stride=26112, body=5,849,088 B, record=5,849,216 B; header fields and
  D174-header rejection; E2M1 table incl code 8 = -0.0.
- Union witness (disjoint masks S=2/S=4, mode 3, sparse+dense vs control vs
  oracle); sign case and preserve-zero dead-positive-weight flush (modes 0..3,
  dense); tiny preserve S=4 tail used=1; edges scales 0..254/sign-zero/tail
  modes 0..3 dense; status bits for missing live bit, tail mask bit, tail
  nonzero activation, nonfinite activation, invalid asc (dead/other token),
  weight scale 255 low/high byte, finite-input overflow -> result, wrong
  block/grid/K/G_MAX=224 shape rejects; D168 padding/valid-code-flip preflight.
- Exhaustive row tails: **N=1..128** and **N=257..320** for S=2 and S=4 mode 3
  (all 64 row-tail residues in ss=128 and cs=256 regimes), stride boundaries
  129/192/193/255/256/321/384/385/512/513, plus N in
  1,2,63,64,65,127,128,129,255,256 across all four modes + dense.
- Exhaustive K last-group tail: **used=1..32** for S=2 and S=4 mode 3 (preserve
  tiny fixtures including dead/padding reads), all four modes + dense for
  used=1,16,24,31,32, tail mask-bit/nonzero-padding rejects (used=1,17,31) and
  -0 padding accepted, G=1 with K=1/32, G=1..9 wave sweep, G=224 with
  K_live=7160 (used=24) S=2/S=4, and G=224 dense control S=2/S=4 modes 0..3.
- Multi-panel ties (panels=2 S=2 identical outputs/index-disjoint); small
  differential cases N=65/125/129 G=9/11/10 all modes dense.
- Production N=1536 G=224 K=7168 S=2/S=4 mode 3 patterns rolling-overlap,
  disjoint-full, random-sparse and K-tail used=24: full-row panel == control ==
  oracle; guard sentinels intact.
- Cancellation: S=2 and S=4 **all active subsets** (2^S): mid-flight commit
  discard-only with guard sentinels and cancelled destinations untouched;
  pre-start rebuild into S=2/S=4 panels plus A139 single-token controls
  preserving order, cancelled identities absent, survivors equal control/oracle
  bits and user destinations. Production S=4 mid-flight all 16 subsets.
- Mutant: fails at union_witness (`want=41100000`=9.0, `got=3f800000`=1.0; only
  the shared last-group column is loaded).
- Totals per build: `PASS bitwise cases=677 rows=305638 panel==control==oracle`.
  ASan+UBSan clean.

Scope not covered: HIP compile/codegen, gfx1151 FP/denorm hardware mode, native
weights/checkpoint, W1 activation quantization, BF16 W2 output, TP all-reduce
order, real masks/router, launch/stream behavior, speed.

## Counts: actual load expressions at 32B/128B granularity

Full tables in `results.txt`; generated masks, G=224 whole expert, 24 row tiles,
256 threads (8 waves), 32 lanes, per panel launch. Warp-level expression =
one source load across 32 lanes. Panel arm: 24 blocks, each handles S tokens and
reads one shared record. A139 arm: 24*S per-token blocks (one launch with
grid.y=S or S launches), each reads the same record for one token; work is per
token with per-token masks (conservative lower bound: e224 route-union-mask
dispatch reads at least as many columns).

Source load expressions counted (`w2_panel_224.hip`):

| site | expression | per-block / per-panel warp-level (panel) | A139 per-token paths |
|---|---|---|---|
| weight scale | `__builtin_memcpy` u16 `block+n` (line 91) | `G` / `24*G` = 5,376 | `24*S*G` = 10,752 (S=2), 21,504 (S=4) |
| weight nibble | `block[ss+j*cs+n/2]` (line 148) gated | `read_cols` / `24*read_cols` | `24*control_read_cols` |
| mask | `masks[a]` u32 (line 107) | `S*G` / 5,376*S | same total 5,376*S |
| asc | `asc[a]` f32 (line 102) | 5,376*S | same total |
| act | `act[32*a+j]` f32 (line 135) | `S*G*32` / 172,032*S | same total |
| LDS partial write/read | `partial[...]` (lines 180-181, finish) | 12,288*S + 12,288*S lane stores/loads per panel | same total |
| output store | `y[...]` (line 207) | 1,536*S per panel | same total |

Granularity per expression (coalesced warp request, aligned bases):
scale 32 lanes x 2 B = 64 B -> 2x32B sectors, 1x128B line (2x line
overfetch; pairs of 64-row tiles share a line across blocks). Nibble 32 lanes x
1 B = 32 B -> 1 sector, 1 line (4 adjacent tiles share one 128B line -> raw
line traffic 4x logical; unique footprint = logical). Mask/asc/act are uniform
4B per warp -> 1 sector, 1 line per expression raw; unique footprints are much
smaller (masks S*896 B, asc S*896 B, acts S*28,672 B; acts live in one 128B
line per (token,group) so 32 j-expressions hit the same line). Raw expression
line counts are an upper bound without cache reuse; unique footprint assumes
perfect L1/L2 reuse and 128B-aligned buffers (mask/asc contract is 4B aligned,
so line count may rise by 1 per array if unaligned; unknown).

Representative results (logical/coalesced executed bytes, no cross-block reuse;
raw sector/line bytes and unique footprints in `results.txt`):

| S | pattern | read_cols (panel) | control_cols | panel data B | A139 data B | saved B | panel nibble raw line B | A139 nibble raw line B |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | overlap_identical | 3,584 | 7,168 | 3,096,576 | 6,193,152 | 3,096,576 | 11,010,048 | 22,020,096 |
| 4 | overlap_identical | 3,584 | 14,336 | 3,096,576 | 12,386,304 | 9,289,728 | 11,010,048 | 44,040,192 |
| 2 | rolling_overlap | 5,376 | 8,960 | 4,472,832 | 7,569,408 | 3,096,576 | 16,515,072 | 27,525,120 |
| 4 | rolling_overlap | 7,168 | 17,920 | 5,849,088 | 15,138,816 | 9,289,728 | 22,020,096 | 55,050,240 |
| 2 | disjoint_full | 7,168 | 7,168 | 5,849,088 | 6,193,152 | 344,064 | 22,020,096 | 22,020,096 |
| 4 | disjoint_full | 7,168 | 7,168 | 5,849,088 | 6,881,280 | 1,032,192 | 22,020,096 | 22,020,096 |
| 4 | disjoint_sparse | 3,584 | 3,584 | 3,096,576 | 4,128,768 | 1,032,192 | 11,010,048 | 11,010,048 |
| 2 | conservative_bits | 4,480 | 8,960 | 3,784,704 | 7,569,408 | 3,784,704 | 13,762,560 | 27,525,120 |
| 2 | preserve_zero_fixture | 6,272 | 8,288 | 5,160,960 | 7,053,312 | 1,892,352 | 19,267,584 | 25,460,736 |
| 2 | one_sparse_one_dense | 3,808 | 3,808 | 3,268,608 | 3,612,672 | 344,064 | 11,698,176 | 11,698,176 |

Whole-expert forced-read classes: conservative live-zero bits 4/group = 896
cols = 688,128 B; preserve-zero-only 4,032 cols = 3,096,576 B; preserve padding
tail (G=224, K_live=7160, used=24) 8 cols = 6,144 B.

Key observations:
- **Union full does not mean zero nibble saving vs controls.** When masks
  overlap, Σ per-token columns > K (rolling S=4: 17,920 vs 7,168); panel reads
  each of K columns once, saving duplicated nibble reads (9,289,728 B + scale
  1,032,192 B vs A139). Disjoint full has Σ=K: nibble saving 0, total saving
  only scale `(S-1)*344,064` B (344,064 S=2 / 1,032,192 S=4). Dense panel
  (`Dense=true`) equals panel bytes when read_cols=K (0 waste); otherwise dense
  waste = 768*(K-read_cols) B (e.g., overlap S=2 2,752,512 B; disjoint_sparse
  S=4 2,752,512 B; conservative S=2 2,064,384 B).
- **Scale load execution saving is always S-fold** (5,376 vs 5,376*S warp
  expressions; raw 32B-sector/128B-line bytes likewise S-fold). Mask/asc/act
  load expressions, unique footprints and executed bytes are equal across arms
  (panel's larger per-block work × 1/S blocks equals controls' per-token
  blocks).
- **Blocks/barriers/LDS/launches:** panel 24 blocks, 24 barriers; batched A139
  grid.y=S has 24*S blocks/barriers, or S launches if split. Launch saving is 0
  when batched, S-1 if split; block/barrier saving is S. LDS partial per block
  2,048*S B (4,096 / 8,192 B) vs 2,048 B; total partial allocation and total
  LDS traffic are unchanged per token (98,304 B/token; 196,608 S=2 / 393,216 B
  S=4 panel traffic). Group segment expected 4,096/8,192 B (verify cross-build).
- **Wave balance:** G=224 gives [28]*8 groups/wave, 0 idle wave-group slots
  (rank G=75: 5 idle/6.67%; G=74: 6/8.11%).

## Mask / union / validation overhead

- Mask loads: 10,752 warp expressions (S=2) / 21,504 (S=4) per panel = same as
  controls; unique mask bytes 1,792 / 3,584; mask tail checks and asc
  validations S*G per block-wave = same total as S controls.
- Union OR overhead (actual source `any_need = any_need || need[s]`, inside the
  j loop): thread-group-j slots per panel = 24*256*28*32 = 5,505,024; source
  `5,505,024*S` lane-ops = 11,010,048 (S=2) / 22,020,096 (S=4); effective
  `5,505,024*(S-1)` lane-ops if the first `false||need0` is simplified =
  5,505,024 / 16,515,072 (= 172,032 / 516,096 warp instructions if executed as
  vector ops; uniform across lanes, could be hoisted to scalar in codegen —
  unknown). Per-token validation/activity/preserve/FMA-gating work is equal to
  S controls; only this union OR chain is added.
- Precompute tradeoff: no host/W1 union buffer is needed because the panel
  still must load every token's mask for per-token FMA gating; a precomputed
  union word (4*G=896 B) would add storage/traffic and not remove mask loads.
  E224's W1 fused bridge `union_mask[z*G+g]=act|force` (1 lane0 store/group,
  4*G B per route entry) serves single-token dispatch; not used here.

## Peak live state

| S | FP32 accum/thread (p[2][4]+sum[2]) | token-live values (x, asc, mask, preserve, need) | named live total | lower-bound 32-bit regs incl ~8 common | LDS partial/block |
|---:|---:|---:|---:|---:|---:|
| 1 (A139) | 10 | 5 | 15 | 23 | 2,048 B |
| 2 | 20 | 10 | 30 | 38 | 4,096 B |
| 4 | 40 | 20 | 60 | 68 | 8,192 B |

E224 cross-build diagnostics for A139 `w2<224>` measured 36 VGPR/38 SGPR/2,048
B group segment/0 spills; dense control 108 VGPR/4,096 B. Actual panel
VGPR/SGPR/spills/occupancy and LDS bank conflicts for the finish col mapping
`t/2+(t%2)*32` are **unknown until cross-build**; S=4's 40 FP32 accumulators +
20 token-live values has explicit spill/occupancy risk and is a gate, not a
measured result.

## Precomputation and peak pack memory

- Native W2 expert = 5,505,024 weight + 344,064 scale = **5,849,088 B**; D168
  HMNL record = 128 + 5,849,088 = **5,849,216 B**; streaming mapper scratch =
  one block_stride = **26,112 B**. Peak pack resident (native source + record +
  scratch both resident) = **11,724,416 B** per expert.
- Single whole-expert record vs 3-shard layout over all 37 layers x 512 experts
  (18,944 experts): 110,807,547,904 B vs 110,812,397,568 B; header saving 256
  B/expert = **4,849,664 B** (~4.85 MB), and avoids bit-changing cross-shard
  reduction.
- Per-panel token buffers (masks + asc + act + y): S=2 73,216 B; S=4 146,432 B;
  resident panel (record + token buffers) S=2 5,922,432 B / S=4 5,995,648 B.
  Act can be a zero-copy W1 mid view in integration; masks/asc/y still required.
  Precomputed union array: none.
- Preflight: pack computes FNV64 over 5,849,088 B body + CRC32 over 120 B
  header; a per-launch deep FNV64 revalidation would read 5,849,088 B (whether
  cached/required is an integration unknown). Host pointer/size/overlap
  preflight is O(1) apart from range checks.

## Conditions for improvement / rival / disproof

- Conditional total-step factor (from directive, no unmeasured phase assumed):
  `1/(1-f+f/s+h)`; 3x requires `f(1-1/s) >= 2/3+h`. f (W2 panel share), s
  (measured speedup), h (union/preflight/panel-wait/cleanup), b/c per-step
  commits and r are all **unknowns** here; no speed/overlap claim.
- Parameterized sparse-vs-dense crossover: dense wins when saved nibble bytes
  `768*(K-read_cols)*line_factor` do not exceed overhead_diff; threshold
  `read_cols/K > 1 - overhead_diff*1000*BW/(768*K*line_factor)`. At BW=160,
  density 0.97, thresholds span 0.924-0.996 for S=2/S=4, overhead 0.5-2 us,
  line factor 1-4; table in `results.txt` shows same-density winner flips with
  overhead and line factor. No universal density threshold.
- Rival cases where independent A139/dense wins: high union density above
  threshold (nibble saving small relative to overhead/spill/occupancy),
  disjoint full (0 nibble saving; only scale saving), late/staggered sparse
  token causing panel join wait, line factor 4 without cross-block reuse, S=4
  spills or occupancy loss.
- Minimal disproof (would flip GO/NO-GO): any bit/status/tail/preserve/
  cancellation/preflight mismatch (none in host replay); mutant not caught
  (caught); cross-build wave32/denorm/spill/LDS failure or no measured gain on
  device (not run here).

## Go/no-go details and next protocol

**GO for cross-build only**, gates:
1. Use D168 HMNL v1 record/header (not D174's header). Cross-build on dev
   build machine only, e.g. mirroring `e224/panels.sh`:
   `HIP_PLATFORM=amd OMP_NUM_THREADS=1 hipcc --offload-arch=gfx1151 -std=c++20
   -O3 -DNDEBUG -Wall -Wextra -Werror -fPIC -fvisibility=hidden
   -ffp-contract=off -fno-fast-math -save-temps -c w2_panel_224.hip -o
   w2_panel_224.o` (add `-fno-gpu-flush-denormals-to-zero`/denormal flags only
   if needed to preserve denorm mode; verify resulting asm).
2. Inspect both `<2/4,224,false>` and `<2/4,224,true>` asm: `.wavefront_size:
   32`, `amdhsa_wavefront_size32 1`, `amdhsa_float_denorm_mode_32 3`, zero
   `vgpr_spill_count`/`sgpr_spill_count`/private segment/scratch, no f64; record
   exact VGPR/SGPR/group segment (expected 4,096 B S=2 / 8,192 B S=4) and
   occupancy. S=4 spill/occupancy failure restricts to S=2 or rejects.
3. Only after that, separate device differential: panel vs S independent A139
   `<224>` blocks (grid.y=S or split) and dense control across modes/tails/
   preserve/cancellation/mutant; exact bits/status/guards. Then matched
   interleaved A/B with real masks/weights, admission, transport, guards,
   errors, cleanup, peak pack memory and TTFT/decode/prefill/p99/slowest-stream.
   Reject on bit drift, validation drift, spill/occupancy regression, or no
   measured gain; retain A139 `<224>` single-token path and dense control
   unchanged; no silent fallback; rollback = non-adoption.

**Exact unknowns:** actual gfx1151 VGPR/SGPR/spills/occupancy and LDS bank
conflicts; device FP/denorm parity; cross-block 128B line sharing and L2 reuse
of duplicate scale/activation reads; real mask sparsity/overlap/preserve/
router ties; token arrival/stagger panel wait; launch/dispatch overhead; memory
BW/clock; native checkpoint/weights, W1 activation quantization, BF16 W2 output,
TP all-reduce order; full-model TTFT/decode/prefill/p99/task success; whether a
caller deep-validates FNV64 per launch; d175 BF16 shared-expert tile is a
separate contract not tested here.

**Next named consumer:** coordinator E (dev-machine cross-build diagnostics for
the shared-native-expert whole-HMNL execution tile), then separate-authorized
device parity/A-B and paired independent review.
