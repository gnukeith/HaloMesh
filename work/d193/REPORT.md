# D193 REPORT — packed active-descriptor W2 consumer (whole expert G=224)

**Result: executable prototype + exact host parity; adopt for sparse/empty, keep full cost
<0.1% step (+3.6% mask-only scan req, +128 B table).** `sha256sum -c manifest.sha256`,
then `bash run.sh` (~22 s, locked core 0, no retained binaries). 1,567 host checks; GCC 16.2.1,
Clang 23.1.8 and Clang ASan+UBSan pass bitwise 4-mode parity; 6 deliberate mutants fail.

## Decision and what is counted

A139 (`a139/w2.hip` / `e224`) spends per tile per slot per group: 1 mask load, 1 asc load,
64 B weight-scale load, 32 activation loads (all 32 j even when mask=0) plus live weight bytes.
Descriptor consumer replaces *mask+groups* with one 16 B wave header + one 4 B packed mask per
active group, keeps A139's stable `g mod 8` wave and ascending `k=g/8` order, and drops all
dead-group traversal loads. Dead validation is *not* dropped: weight scale 255 once at load,
dead asc + dead 32×act at prep. New error bit `16` (`desc`); existing bits 1/2/4/8 unchanged.

### Table layout (per slot, `alignas(128)`, fixed max 1024 B)
- 8 × 16 B headers = 128 B (one load/wave/tile):
  `w0 = count[0:4] | dead_asc[5] | load_scale_bad[6] | dead_act[7] | off[8:16] | rsvd[17:31]`,
  `bitmap[27:0]` (k active bits), `hash = FNV(mask ^ k*0x9e3779b9)`, `magic "DSC1"`.
- entries = active mask uint32 packed per wave ascending k, prefix offsets; max 224·4=896 B.
- Prep: full g=0..223 scan, bucket by g%8/k ascending; dead groups check `asc` power-of-two and
  all 32 act == ±0 (A139 activity); active groups keep consumer asc/tail/scale/act/weight path.
- Consumer per active k: header gives bitmap/off/hash; ctz k ascending -> entry mask -> live
  asc/scale/act/weights; checks magic/rsvd/count==popcount/bitmap tail/off bounds/mask!=0/hash.
  Dead gap +0 canonicalization (`sum=sum+0` before next active or after trailing dead) kept;
  witness only fails mode0 without it (+0 vs -0).
- Load: `record_scale_bad` scans N·G scales (344,064 B/record, 10,752 s/2,688 l); fuse into
  D189 force/body scan (it already reads scales) → **0 extra bytes**. Prep writes per-wave
  dead_asc/load_bad/dead_act flags; host preflight `validate_desc_exact` rejects stale mask/
  bitmap/offset/alias/duplicate against live masks.
- Prep memory/bytes: table 1024 B/slot persistent; prep scratch 896 B masks + ~64 B counts
  (per slot warp); peak pack U=1/2/4/8 = 2,816/4,736/8,576/16,256 B (table+raw masks+scratch).
- Prep kernel 1 warp/slot: coalesced 32-mask chunks + dead-group 128 B warp act row; one prep
  launch (`hm_w2_desc_prep<224>`, grid U) + one consumer launch, or fuse prep as D186/W1-bridge
  epilogue (then no extra launch). Prep is distinct from D186 raw-mask writer and D189 panel.

## Per tile/slot mask scan (24 tiles slot total in results)

| pattern | active | A139 mask req s/l | D193 desc mask req s/l | A139 mask B | D193 desc B | table cold L |
|---|---:|---:|---:|---:|---:|---:|
| empty | 0 | 224/224 | 8/8 | 896 | 128 | 1 |
| paired | 112 | 224/224 | 120/120 | 896 | 576 | 5 |
| scattered | 112 | 224/224 | 120/120 | 896 | 576 | 5 |
| full | 224 | 224/224 | 232/232 | 896 | 1024 | 8 |
| 50% zeros (`0xAAAAAAAA`) | 224 | 224/224 | 232/232 | 896 | 1024 | 8 |

Worst-case growth (full): mask scan **+3.57% s/l, +128 B (+14.3%)/tile, +1 cold line**.
Whole step incl. asc/scale/act/weight + prep: **+0.070% sectors / +0.059% lines / +0.076%
bytes** (U1 365,568→365,824 s; 360,192→360,406 l; 6,580,224→6,585,216 B). One-time scale
load, if not resident/fused: +3.01% s / +0.86% l / +5.30% B on full; paired/scattered
step+load 0.554/0.535/0.706× A139; empty step+load 0.058/0.016/0.266×.

## Prep + step ledger (N=1536, G=224, U=1; ×U exactly for U=1,2,4,8)

| pattern | prep payload rd+wr | prep PRD/PWR issued s/l | prep ops | A139 trav s/l/B | D193 step s/l/B (prep+trav) | growth step s/l/B | cold L A→D |
|---|---:|---:|---:|---:|---:|---:|---:|
| empty | 30,464+128 B | 952/238 +4/1 | 7,616 | 193,536/188,160/1,075,200 | 1,148/431/33,664 | 0.0059/0.0023/0.0313 | 2,926→239 |
| paired | 15,680+576 B | 504/126 +20/8 | 4,144 | 204,288/198,912/1,419,264 | 108,236/105,158/900,992 | 0.5298/0.5287/0.6348 | 5,614→4,275 |
| scattered | 15,680+576 B | 504/126 +24/12 | 4,144 | 196,224/190,848/1,161,216 | 100,176/97,098/642,944 | 0.5105/0.5088/0.5537 | 3,598→2,259 |
| full | 896+1024 B | 28/7 +36/15 | 672 | 365,568/360,192/6,580,224 | 365,824/360,406/6,585,216 | 1.00070/1.00059/1.00076 | 45,934→45,942 |
| 50% zeros | 896+1024 B | 28/7 +36/15 | 672 | 279,552/274,176/3,827,712 | 279,808/274,390/3,832,704 | 1.00092/1.00078/1.00130 | 24,430→24,438 |

U=2/4/8 are exact ×2/×4/×8 (results.txt): e.g. scattered U=8 step 801,408/776,784 s/l,
5,143,552 B vs A139 1,569,792/1,526,784 s/l, 9,289,728 B; table written 4,608 B (max
alloc 8,192 B). Empty U=8 step 9,184/3,448 s/l vs 1,548,288/1,505,280. Prep ops U8
60,928 empty / 34,048 sparse / 7,168 full. Prep traversal category split (U1, results):
empty META 5,376→192, ASC 5,376→0, WS 10,752/5,376→0, ACT 172,032→0; paired META 2,880,
ASC 2,688, WS 5,376/2,688, ACT 86,016, WD unchanged; full META 5,568 (+192 header),
ASC/WS/ACT/WD equal; halfzeros WD 86,016.

Break-even vs A139: full overhead 256 s/214 l/4,992 B/slot; dead group saves 864 s/840 l/
4,800 B traversal and costs ~4 s/1 l/128 B prep → **1 dead group (~0.5%) pays step-only;
2 pays bytes; with uncoupled per-step scale scan need 13 dead (5.8%) for requests and 75
(33%) for bytes**. Therefore fuse scale-255 scan into record load/D189 or keep records
resident; if records are re-scanned each step, threshold ~1/3 dead for byte-bound full/sparse.
If active fraction is 100% and launch extra matters, A139 mask scan is within 0.1% and avoids
prep launch/table; otherwise descriptor path wins.

## Exactness / validation / mutants

- Parity: independent A139 dense stage vs real `w2_desc.hip` mock replay, 4 input/output
  flush modes; patterns × N=64 U=2, production N=1536 U=1 halfzeros, N=1/17/65 scattered U=2,
  G=74 K_live=2360 partial tail, gap witness; all output bits equal. Dead invalid:
  scale255 load, dead asc=0 -> scale, dead act nonzero -> activity; active path unchanged.
- Mutations (run.sh): drop hash → `FAIL stale mask consumer desc`; drop magic;
  drop gap +0 → mode0 `want=00000000 got=80000000`; drop dead-act check; drop dead-asc check;
  ignore load flag. Duplicate/alias wave offset caught by consumer hash + validator; coherent
  stale mask+rehash passes consumer but validator rejects and status/activity differs; extra
  bitmap bit caught; offset=224/magic caught. Validator compares all headers + written entries.
- Limits: L2 host replay/count; no HIP build/device/VGPR/LDS/barrier/timing. Assumes 16 B
  header load one transaction/wave (if compiler splits into 4 dwords: +24 req/tile header,
  still +0.3% full), ideal warp coalescing, 32 B sector /128 B line, no cross-tile cache
  reuse in issued counts; cold unique sets exact from addresses. Real mask sparsity/expert
  sharing, prep launch latency, D189 fuse parity and device FP/memory ordering unmeasured.
- Handoff E: table array `DescSlot[U]` align128 (1024 B stride), call `hm_w2_desc_prep`
  (or host `prep_slot_host`) with `load_bad=record_scale_bad(rec,N,G)`; launch
  `hm_w2_desc_launch` same grid `(ceil(N/64),U,1)`/block256; check status incl bit16.
  Raw masks producer D186 unchanged; W2 panel D189/lay unchanged; no fallback/retry. Reject
  adoption on any bit/status drift or device VGPR spill regression; keep A139 dense path for
  all-active + extra-launch sensitive case.
- Source/inputs: `w2_desc.hip` (consumer<224>, device prep<224>, host prep/validator/load),
  `test.cpp` (parity+ledger), `run.sh`; sha256 in `manifest.sha256`.
