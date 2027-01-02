# D189 PLAN: 2/4-stream W2 panel on whole-expert 224-group packed HMNL v1

## Assignment / scope

E D189, lock 4, own `work/d189` only. Inputs read-only:
`compare-v1/e224` (whole-expert source, diagnostics, cross-build evidence) and
`compare-v1/d174` (2/4-token rank-shard panel + host replay + price model).
Produce HIP source only (no HIP compile/device run), strict C++ host replay,
exhaustive tail + cancellation tests, broken union-mask mutant, load/mask/LDS/
peak-live-state accounting, REPORT.md, checksums, reproducible command, and a
go/no-go for cross-build on a shared-native-expert execution tile.

## Current full path / cost (measured or source-derived only)

- Whole native routed W2 expert: N=1536 rows, K=7168 cols = 224 MXFP4 groups.
  HMNL v1 geometry (Q/e224 d168_mapper.hpp): ss=roundup128(1536)=1536,
  col_bytes=(1536+1)/2=768, cs=roundup128(768)=768, block_stride
  ss+32*cs=26112 B, body 224*26112=5,849,088 B, record 5,849,216 B.
  Scale bytes N*G=344,064 B; nibble bytes (N/2)*K=768*7168=5,505,024 B.
- Existing D174 panel is rank-shard only: `<2,75>`/`<4,75>` instantiations;
  75/75/74 K-sharding changes output bits (Q/e224 D168 cross-shard witness), so
  it is not qualified for a whole-expert tile. D174's host header writer also
  uses `0x484d4e4c` ("LNMH") and rank/N fields at +6/+12, incompatible with the
  pinned Q/e224 D168 HMNL v1 header (`0x4c4e4d48` = bytes "HMNL"; hdrBytes +6,
  alignBytes +8, flags +10, rank +12, N +16, G +20, K_live +24, body/scale/
  col/block strides +32..+56, FNV64 digest +64, CRC32 of first 120 B at +120).
  The body layout matches; kernel `stage` ignores header fields. D189 fixes
  preflight/header to D168 HMNL v1 and records the defect.
- Independent A139 masked single-token path (`e224/w2.hip` `<224>`): one launch
  per token; each reads the full scale row set (N*G=344,064 B logical) and its
  own nibble columns; 8 waves own `g mod 8`, lane owns rows `tile*64+2*lane` and
  `+1`, j=0..31 chains q=(j/2)%4, tree `(p0+p1)+(p2+p3)`, `((v*asc)*ws)`,
  shared partial[8][64], finish `(v0+v2)+(v1+v3)`. Diagnosed by Q/e224
  cross-build (`panels.log`): `<224>` wave32, 36 VGPR, 38 SGPR, 2048 B group,
  0 spills, denorm mode 3, no f64/scratch; dense control 108 VGPR/4096 B.
- Multi-token panel saves one shared scale read and one shared weight-byte read
  per union-needed column across S tokens, and S-1 launches, while adding
  per-token live state, 2048*S B LDS, 10*S FP32 accumulators/thread, union gate,
  panel join/wait, and possible S=4 spill/occupancy cost (unknown pre-build).

## Work to remove / replace

1. Remove G_MAX=75-only panel instantiations; explicit whole-expert `<S,224,...>`.
2. Replace D174's non-D168 header/preflight with pinned Q/e224 D168 HMNL v1
   field offsets, magic bytes, CRC32, FNV64, padding/odd-row/column checks and
   exact body roundtrip.
3. Remove duplicate `asc[a]` source load per (token,group): one load reused for
   validation + multiply; arithmetic bits unchanged.
4. Replace per-column `S-1` OR union chain with per-group live-union mask
   `m_union = OR_s masks[a]` (`S-1` ORs/group) plus `any_preserve` sticky OR and
   per-column gate `((m_union>>j)&1) || any_preserve` = exact OR_s need_s, while
   per-token `need[s]` still gates FMAs identically to A139.
5. No single-token dispatch implementation in this artifact; independent A139
   paths exist only as the comparison/control in host replay.

## Assumptions and conditional end-to-end opportunity

- Whole-expert record (G=224) preserves A139 fast8 global `g mod 8` grouping and
  reduction order; 224/8=28 groups/wave exactly (zero wave imbalance).
- Per-token masks/act/asc/y arrays remain A139-shaped; panel launches one
  `grid=(ceil(N/64), panels, 1)` with `block=(256,1,1)`; output staging per
  token; cancellation is discard-on-commit from isolated slices or pre-start
  survivor rebuild.
- Conditional improvement: if union-needed columns A_U < sum_s A_s, shared
  weight+scale load saving must exceed added union/LDS/register/occupancy/
  wait cost. For conditionally exposed W2 phase fraction f at speedup s with
  added cost h, end-to-end ratio is 1/(1-f+f/s+h); 3x needs f(1-1/s) >= 2/3+h.
  All of f, s, h, real masks, cache-line reuse, spill/occupancy are unknown
  until cross-build/device measurement; no speed claim is made.
- Counterargument / rival: independent A139 per-token launches win when
  A_U approaches K (e.g., disjoint full union), when line-factor overfetch (128B
  line = 4x 32B nibble request without cross-block reuse) or union overhead
  dominates, when tokens arrive staggered/late (panel join wait), or if S=4
  register pressure spills. Dense control (`Dense=true`) is the exact-compatible
  dense baseline showing the sparse-vs-dense crossover.

## Minimal disproof

- Any 1-bit mismatch panel vs independent A139 control (or dense oracle) for
  S=2/4, whole G=224, all modeled FP modes 0..3, any row/K/G tail or preserve
  witness -> NO-GO.
- Any tail mask/status/tail-padding/preserve/cancellation/destination-guard
  drift. Any D168 HMNL v1 preflight field/payload drift missed.
- Broken union-mask mutant not caught.
- Cross-build showing non-wave32, non-strict denorm mode, FP64, scratch/spills
  beyond gate, or LDS/regression -> reject or restrict to S=2.

## Exactness contract (unchanged from A139/D174)

Per token: same lane mapping, j-chain order, FMA/ADD/MUL sequence with RN-even
`__fmaf_rn/__fadd_rn/__fmul_rn`, tree orders, asc then ws, wave partial LDS,
finish tree; signed-zero/preserve-zero sticky behavior; mask/live/tail bit
checks; nonfinite activation -> activity; weight scale byte 255 -> scale;
asc must be positive finite power of two (including subnormal power) -> scale;
nonfinite output -> result; no reassociation, contraction, fast-math; wave32.
Each token's FMA gating is `need[s]=live||preserve[s]`; shared weight byte load
is gated by `any_need = (OR_s live_bits) || (OR_s preserve)` (or unconditional
when Dense=true, still per-token FMA-gated). Union mask only chooses the shared
load, never whether a token's FMA runs.

## Independent validation

- Strict host replay executes the actual `w2_panel_224.hip` source under
  `-std=c++20 -O2 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra
  -Werror` with GCC 16.2.1 and Clang 23.1.8, plus Clang ASan+UBSan; four modeled
  input/output flush modes. Independent A139 single-token control + dense
  row-major oracle; D168-format preflight; exhaustive row tail N=1..128,
  K-last-group used=1..32, production N=1536/G=224/S=2,4, exhaustive
  cancellation subsets for S=2 and S=4 (pre-start rebuild + mid-flight commit),
  broken union-mask mutant must fail with diagnostic.
- Load-expression counting at 32B/128B granularity (warp-expression footprint
  plus unique block/panel sector/line floor), mask/union/validation overhead,
  LDS bytes/traffic, peak live state (accumulators, live scalars, LDS), and
  precompute/pack memory (native+HMNL+block scratch, header saving vs 3 shards),
  with exact unknowns listed.
- No upstream code executed; no HIP compiler/device/network/target; one core
  via assigned lock 4; scratch bounded and cleaned.

## Future isolated hardware / cross-build protocol

1. On dev build machine only (separate authorization): cross-build
   `w2_panel_224.hip` for gfx1151 with wave32, strict FP flags, `-save-temps`;
   verify `.wavefront_size: 32`, denorm mode 3, no f64/scratch/spills within
   gate, report VGPR/SGPR/LDS/spill for S=2/S=4 sparse+dense.
2. Only after cross-build gate: device differential panel vs S independent A139
   `<224>` launches (and dense control), all modes/tails/cancel/mutant, exact
   bit/status parity and guard sentinels.
3. Matched interleaved A/B with real masks/weights, admission, transport,
   guards, errors, cancellation, cleanup, peak pack memory, TTFT/decode/prefill/
   p99/slowest-stream; reject on bit drift, spill/occupancy loss, or no gain.
4. Retain A139 `<224>` single-token path and dense control unchanged; no silent
   fallback; rollback is non-adoption.

## Deliverables in work/d189

`PLAN.md`, `w2_panel_224.hip` (HIP source only), `w2_panel_224_union_mutant.hip`
(intentional broken union mask negative control), `test_d189.cpp` (strict host
replay + exhaustive tests), `count_loads.py` (load/granularity/mask/LDS/live
state/precompute accounting), `run.sh`, `results.txt`, `REPORT.md`,
`manifest.sha256`.
