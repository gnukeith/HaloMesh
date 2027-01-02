# D243 PLAN - one D186-rounded route through D204 binding to dense4 / masked HMNL / D207 D5

## Decision and falsifier

Question: with the real D186 producer output (decoded E4M3 act, typed E8M0
scales, active/force/union masks) routed by D187 -> D204 join (171/171/170,
K=7168, one whole expert per record), and D207 single-copy D5 records from the
same M spans, do the three actual readers (e224 `dense.hip`, e224 `w2.hip`
masked, e224 `d5.hip` with dense_threshold=33) give bit-identical rows to an
independent native-weight oracle and to each other, in original token/route
order, with every fault blocked before publish?

Falsifier (first mismatch is a decision): any output word differs between
dense4 / masked HMNL / D5 / Oracle, or between assembled token/route rows and
per-slot oracle; any clean status != 0; any loader/join check accepts a swapped
valid expert, stale publication after precheck, invalid scale on an omitted
group, or a postcheck failure that still publishes; 171/171/170 or K=7168 is
lost; old 75/75/74 K-shard shapes are accepted or the 51/65-row mismatch witness
disappears.

## Existing path / target arithmetic

- D186 producer (`d169_bridge.hpp`, copied from Q/d186 via Q/d202): raw F32 W1
  mid [tokens*topk][7168] -> BF16 clamped relu2 -> E4M3/MXFP8 group quantizer ->
  decoded act + typed E8M0 + post-E4M3 active mask + static force + union.
- D204 `Join`: D187 `WindowPlan` -> D185 `Table` HMNL records -> D182 planner
  rows (slot-major launch rows) with pre/post stamps (gen/digest/ptr).
- D207 `Loader`: M spans -> D5-MX 5,849,088 B records directly (tile scratch
  243,712 B, in-stream inverse+FNV64); needs a D204-style window stamp/check.
- Readers (host replay, strict IEEE, exact kernel bodies): `hm_w2_dense<224>`
  tile128 dense4, `hm_w2_nm_fast8<224>` masked, `hm_w2_d5_fast8<224>` D5-MX
  threshold 33. No `stub_rows`.

## Work / adapter (smallest exact)

1. `d243_bridge.hpp`:
   - `Prod` typed adapter: E8M0 byte -> exact A139 float asc; per-row row
     buffers filled via D204 `fill_batch` + asc overwrite (mask/act copies from
     union mask and wslot act).
   - `D5Join`: bind D187 window rows to D207 slots (load/reuse/zeroize, rank
     owner 171/171/170, stamp {s,z,expert,local_rec,wslot,gslot,gen,digest,ptr});
     precheck (O(rows) meta + asc validity), postcheck (same + optional deep
     FNV64 record digest), gather to gslot; mirrors D204 JErr/CheckStats.
   - `run_dense4/run_masked/run_d5` replay launch using actual e224 kernels;
     `oracle_slot` native-weight reference; `route_rows` digest/order helpers.
2. `d243_join_check.cpp`: cases C=1/2/4/8 sharing + single-expert C=8 + 2-window
   win4, active experts 1..3 per case covering 0/170/171/341/342/511; D186
   chunked at M<=4 (two chunks for 8 tokens; masks OR); independent producer
   quantizer oracle and force scan; independent native W2 oracle; compare every
   word; per-token/route copy counters; negative controls (omitted-group scale
   float 0/1.5/+inf + typed255 + weight255, swapped valid experts table/arena/
   D5 meta/deep, midflight stale table + D5 slot + arena digest, postcheck no
   publish); K-shard rejection + 51/65 witness; one-bit self test.

## Conditions / cost

Per-route copies counted: mask 896 B, act 28,672 B, asc init 896 B + real 896 B,
y sentinel 6,144 B, gather 6,144 B, publish 6,144 B per reader; typed->float
adapter 224 B read + 896 B write per route. Hot HMNL checks 1,296 B/row
(pre136+post136+begin 1024) vs full 5,849,216 B scan; D5 hot meta ~40 B/row
+ asc 896 B; deep D5 FNV 5,849,088 B/row only on demand. Loads one-time per
window/row and charged separately. No device/HIP/real-weight/timing claim: L1
source/math + L3 host synthetic.

## Disproof / next

Any word/status mismatch, post-gate publish leak, swap acceptance, or 171/170
or K7168 break = reject integration. Next named consumer: ME14 (rows in
token*topk+k order + digest) and Coordinator E cross-build/device differential.
