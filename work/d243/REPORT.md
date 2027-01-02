# D243 REPORT — D186 rounded route -> D204 binding -> dense4 / masked HMNL / D207 D5

**Verdict: PASS.** One command routes real D186 producer output (decoded E4M3
act + typed E8M0 + active/force/union masks) through D187/D204 HMNL planner
and D207 single-copy D5 loader into the three actual e224 readers on identical
full-size synthetic data (`N=1536, G=224, K=7168`, 512 experts, 171/171/170,
1..3 active experts in scratch). Every output word of every reader equals the
native-weight oracle and each other; faults are rejected before publish.
**581,853 checks; 317,952 output words compared (69 routes × 1536 × 3 readers
× oracle/parity); 0 mismatches.** g++ 16.2.1 == clang++ 23.1.8 (all lines but
host TIME_MS). Full run 22.8 s / 15.7 s, max RSS 400,632 / 400,896 KiB (<450
MiB), 4 scratch shard files <=11.7 MB each + 5.85 MB dummy.

Reproduce (pins d202+sup, d204+sup, d207+sup, d185, d186, d187, e224, e-match,
15 input hashes; core 0 lock; scratch cleaned):
`bash work/d243/run.sh`

## 1. What was built (smallest exact integration)

`d243_bridge.hpp` (header-only, 448 lines) + `d243_join_check.cpp` (driver,
2095 lines):

1. **Producer adapter (D186 -> D204 rows)**: D186 runs in M<=4 chunks (two
   chunks for 8 tokens; active/union masks ORed across chunks, force identical
   check). Output rows kept `gslot = token*topk + k`. Typed `E8M0Scale` byte ->
   exact A139 float asc (`0 -> 2^-127`, `1..254 -> code<<23`, bits checked);
   mask copied into `WindowPlan::union_mask` by expert (D169 first-seen z ->
   D187 expert-asc z). `fill_batch` copies masks/act per row; asc overwritten
   with real D186 scale per gslot.
2. **D204/D182 HMNL**: `Join::bind_window` -> `begin_step` (precheck 136 B/row
   + D182 begin hdr 128 + asc 896 = 1,024 B/row) -> actual kernel replay ->
   `drain_step` (complete + postcheck 136 B/row) -> gate -> `gather_rows`.
   `dense4` replays on the same planner arena/rows (grid `12×S`, no mask);
   masked replays `hm_w2_nm_fast8<224>` (grid `24×S`, row-major masks/act/asc).
3. **D207 D5 join (`D5Join`)**: same D187 WindowPlan row/rec validation as
   D204; binds row `s` to D207 slot `s` (`zeroize+load` or reuse same expert;
   load failure scrubs, no publish), stamp `{s,z,expert,local_rec,wslot,gslot,
   gen,digest,ptr}`, precheck = 48 B meta + 896 B asc/row, postcheck = 48 B
   meta (deep FNV64 5,849,088 B/row on demand), gather to gslot. D5 replays
   `hm_w2_d5_fast8<224>` threshold 33 on `d5.Loader::record(0)`.
4. **Oracle / rows**: native-weight scalar ordered reference (`q=(j/2)%4` FMA,
   `(v*asc)*ws`, wave g%8, finish tree, strict flags) per route slot; published
   rows in `gslot=token*topk+k` order with FNV64 (table below), ROW/ROWMAP lines
   give every `(token,k,expert,rank,local_rec)` for ME14.

## 2. Cases (active 1..3, K7168, 512/3=171/171/170)

Full-width D202 raw witnesses per case (observed):
C1 `raw03125=1129 raw_neg=6372 raw_sub=338 raw_negzero=1042 bf16_sub=99
pre_round_zero=2145 tie127=2007 e4m3_sub=1022 scale_zero=9 scale_non127=41
force_only=96`; C8/W2 grand 6,000+ special counts (results.txt). Producer act,
typed scale, active, force (independent native scan), union, force_static all
checked per slot/group (oracle quantizer reimplemented independently).

| case | tokens | topk/routes | max C / sharing | active experts | windows | rows FNV64 (masked=dense4=d5=oracle) | checks |
|---|---:|---|---:|---|---:|---|---:|
| C1_share1 | 3 | 1 / 3 | 1 | 0,170,171 (cross 0/170/171) | 1 | `bc76d182e457ad0b` | 28,288 |
| C2_share2 | 3 | 2 / 6 | 2 | 170,341,342 (cross 341/342) | 1 | `678adb5a9bad795b` | 52,545 |
| C4_share4 | 4 | 3 / 12 | 4 | 170,171,342 | 1 | `3821429f24e9e879` | 100,808 |
| C8_share8 | 8 | 3 / 24 | 8 | 170,171,342 | 1 | `91a8540ccb69839b` | 198,993 |
| C8_single511 | 8 | 1 / 8 | 8 | 511 only (rank0/1 empty) | 1 | `3906632feef53e21` | 66,721 |
| W2_win4 | 8 | 2 / 16 | 3/window (win4) | 0,171,511 | 2 | `0f19d3834a28e0c0` | 134,483 |

Empty ranks (`C1` rank2, `C8_single511` rank0/1), boundary experts
170/171/341/342 and 0/511, duplicate routes (shared run C=8), cross-window
rebind/reuse (`W2`: D5 loads 9, reuses 7; 16 row-bindings) all exact.
D182/D185/D207 partition asserts 171/171/170 each case; `plan.geom`
`N=1536,K=7168,G=224,rec=5,849,216`; D169 whole shape `K_live=7168`.

## 3. Fault matrix (all observed in results.txt)

- **Invalid scale on omitted group** (`g=3` has `union_mask=0`, act all 0):
  * direct `asc=0.0` and `1.5` -> masked/dense4/d5 all `err=4`; `asc=+inf` ->
    all `err=12` (scale|result), word parity all readers.
  * integrated `asc=0`: D204 `begin_step -> scale`, D5 precheck `scale`, no
    epoch/launch; no publish.
  * typed scale code 255 at omitted group -> real D186 `verify_bridge_outputs`
    `err=512 (kScale)` pre-publish; adapter rejects >254.
  * weight scale byte 255 at omitted group (HMNL scale plane `128+g*26112`,
    D5 `g*1088`) -> masked/dense4/d5 all `err=12` (4|8).
  * D207 loader on M source scale255 (rank0 shard, row0,g3): `Err::Scale`
    detail `0x30000` = `(g<<16)|row`, arena all-zero, slot Empty, publish=0;
    reload after restore ok (`published=0 reload=ok`).
- **Swapped valid experts**:
  * table swap (0<->170 rank0, both deep-valid): fresh bind `SealMismatch`,
    no launch; bound precheck `DigestMismatch`.
  * planner arena row swap (both deep-valid): precheck `ArenaMismatch`, no
    epoch; naive masked/dense4 replay differs **3072 words each**.
  * D5 arena record swap: meta check `ok` (48 B fields), deep FNV64 check
    `ArenaMismatch` over 5,849,088 B; naive D5 differs **3072 words**.
  * D5 loader valid record swap (slot0=e170, slot1=e0): old stamp rejected
    `DigestMismatch`; rebind reloads correct owners; clean recovery exact.
- **Stale after precheck / postcheck must not publish** (C2):
  * precheck stale table gen -> `StalePublication`, launched=0, published=0.
  * midflight table Tx commit gen+1 after `begin`: planner complete `ok,
    y_ready=1`, post `StalePublication`, gate=0, untouched sentinel (published
    0); D5 gate still 1; rebind+clean exact digest.
  * midflight D5 `zeroize+load` same expert (gen+1): HMNL gate 1, D5 post
    `StalePublication`, gate=0, published=0; clean recovery exact.
  * midflight arena digest byte flip + header CRC recompute: post
    `ArenaMismatch`, gate=0, published=0; restore+clean exact.
- **K-shard rejection preserved**: d169 `make_shape(2400/2368,...)` ->
    `kShape`; shard record sizes 1,958,528/1,932,416 vs whole 5,849,216;
    reproduced **51/65 rows differ (seq; right 49/65)** for 75/75/74 N=65
    seed 377815040 (`KSHARD` line).
- **Harness self-test**: one flipped bit -> exactly 1 mismatch.

## 4. Checks, copies and pricing

- Hot check bytes/row: HMNL pre 136 (128 hdr + 8 arena digest), post 136,
  begin separate 128 hdr + 896 asc = **1,296 B/row** vs 5,849,216 full scan
  (4,513×). D5 pre = 48 meta + 896 asc = 944 B/row, post 48 B/row; deep FNV
  option 5,849,088 B/row (used only for bind/swap proof). Observed table:
  C8 24 rows: `hm_pre=3264, hm_post=3264, d5_pre_meta=1152, d5_pre_asc=21504,
  d5_post_meta=1152`.
- Per-route copies (measured bridge operations, excluding one-time loads):
  typed->float scale adapter 224+896 B; mask 896 B; act 28,672 B; asc init
  896 B; asc overwrite 896 R+896 W; y sentinel 3×6,144 B; gather 3×6,144 B;
  publish 3×6,144 B = **94,816 B / route** (exact op counts in COPY_RATE).
  Per token = topk × 94,816 B: 94,816 (C1/C8s), 189,632 (C2/W2), 284,448
  (C4/C8). Total C8 = 2,275,584 B / 163,776 ops. Producer raw+act = 2×28,672 B
  per route + masks (3U·896 B) for 4-slot chunk; charged separately
  `PRODUCER_STATS`.
- Loads (one-time per active row; W2 reuses): D185 build read+verify+FNV+write
  = 17,547,264+128 B per active expert (3 experts: 52.6 MB); D207 span+inv
  read+scrub = 29.5 MB/expert-load (C8 24 loads: 140.4 MB each of span/rec/inv
  + 5.85 MB scrub; C8 bind FNV 140.4 MB), scratch 243,712 B/loader.
- Timings (host L3 only, one core, no exclusions): producer 35–107 ms, setup+
  loads 225–1695 ms, clean 3-reader replay 345–3728 ms per case; total
  g++ 22.8 s / clang++ 15.7 s. Synthetic only; no device claim.

## 5. Uncertainty / gaps

- Host CPU replay of exact e224 bodies with staging shim; no HIP build, device
  denorm/tanh, wave32 codegen, GPU timing, real weights (110 GB) or page-cache/
  RDMA behavior. Arithmetic scope: host IEEE mode 3; 4-mode device parity still
  Coordinator E cross-build.
- Per-row D204/D5 duplication: each launch row loads its own HMNL/D5 record
  (row count = slots), so C=8 costs 8 copies per expert in scratch; a
  shared-record run mapping (C entries one record) is the next memory saving
  if E wants it (D187 already runs C entries under one record).
- D5 hot identity is slot metadata (expert/gen/digest/ptr) + asc; arena-only
  byte swap needs the deep FNV64 (5.85 MB/row) or a sidecar per-row tag; HMNL
  catches arena swap hot via header digest@64.
- Synthetic M shards: 1 dummy + 3 rank files (<=11.7 MB/file to respect
  ulimit -f 16384). Real M shard-layout mapping of non-active spans unneeded.
- No device/full-model speed claim; no native weights touched; no artifacts
  outside `work/d243`.

## 6. Handoff to ME14 / Coordinator E

- **ME14 rows**: run binary prints `ROW gslot=token*topk+k token k expert rank
  local_rec` + `OUTROWS ... fnv_*`; in-memory `pub[3]` rows are
  `total_slots × 1536` row-major gslot order (token0 k0..K-1, token1 ...),
  identical across readers/oracle. Use `d243_bridge.hpp` `D5Join::gather_rows`
  / `publish` pattern for residual-combine input.
- **Named next E test**: cross-build `hm_w2_dense<224>`, `hm_w2_nm_fast8<224>`,
  `hm_w2_d5_fast8<224>` (threshold 33) with D186 producer on gfx1151; feed
  `d243` fixture act/asc/mask/rows (digests above), compare every device word/
  status and the same omitted-group/swap/stale faults; only then matched dense4
  vs masked vs D5 timing. Keep 171/171/170+K7168.
