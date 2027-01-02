# D295 REPORT — D273 lease -> D281 dispatch -> checked residual consumer

**Verdict: PASS (L3 host synthetic).** 6518 checks, 0 failures; g++ 16.2.1 and
clang++ 23.1.8 clean outputs byte-identical; 2/2 adapter-guard mutants killed.
Repro: `bash run.sh` (lock 4 / core 4, strict flags, pinned hashes, 7 manifests).
Measured whole runner: g++ wall 24.92 s / maxrss 520,952 KiB; clang++ 24.13 s /
526,884 KiB (both < 650 MiB; `time.txt`). No native parity/speed claim.

## 1. Handoff (actual APIs, no rewrite)
- `d273_adapter.hpp:358` `Runner::launch` (`:496`) keeps per-flight
  `LeasedJoin` (flight table leases + route masked/dense4 leases) and per-slot
  `LeasedD5` leases until `complete` (`:643`) / `commit` (`:766`); `flight(wi,r)`
  exposes `hb`/`db` stamps (`gen,digest,ptr,wslot,gslot,z,expert,local_rec`),
  `y_dense`,`y_d5`, `bufs.y`, `snap_hmnl/snap_d5` (Copy), `mask_cp/dense_cp/d5_cp`.
- `d295_adapter.hpp` `RowTag` + `Wire`: per-gslot `(gslot,token,k,wslot,z,
  expert,local_rec,rank,layer,group,epoch,gen,digest,rec_ptr,y)` + `part[R][T][N]`.
  `extract_window` deep-checks HMNL (`full_scan` body FNV/rank) + D5
  (`fnv64==stamp`), then persistent acquires a per-row consumer table lease
  (`LeasedJoin` table) and D5 `Lease5Handle` kept across dispatch + tail;
  copy arm reads D273 `snap_hmnl/snap_d5` + copies y (frees snapshot after
  extract, so peak is one window).
- `dispatch`: exact D281 `build_partials` order (slot order inside rank,
  `dst=fadd(dst,fmul(w,y))`, no FMA/reassociation; `part_mul=part_add=slots*N`);
  `part` wire = `R*T*1536*4` (`18,432 / 36,864 / 147,456 B` for T1/2/8).
- Checked consumer: `wire_check` tags -> `me14::validate_slots` gate ->
  `me16::validate_operands` + `reduce_span F32_F32 Asc ((p0+p1)+p2)` ->
  `me14::latent_norm`/`up_proj_rows`/`d199::shared_reduce(S=1)`/`combine_rank_fused`
  -> `d262::read_norm_single`; exact 0 diff vs frozen `me14::join`
  (`LatentCast::kF32`, `kRankPartialOrder`, fused residual) and vs
  `d262::indep::run` on every case. Pins revalidated pre/post tail, released once.

## 2. Frozen synthetic cases (224 groups, N=1536 K=7168 topk=2, 8 whole experts)

| case | T | slots | unique/disjoint/shared | windows rows r0/r1/r2 |
|---|---:|---:|---|---|
| T1_disjoint | 1 | 2 | 2 / 2 / 0 | 1: 1/1/0 |
| T2_disjoint | 2 | 4 | 4 / 4 / 0 | 1: 1/2/1 |
| T2_shared | 2 | 4 | 2 / 2 / 2 | 1: 2/2/0 (same {0,171} both tokens) |
| T8_mixed | 8 | 16 | 8 / 8 / 8 | 0:2/4/2, 1:4/1/3, cross-window reuse |

Each arm checked: masked==dense4==D5==D243 oracle bit-exact all readers/slots;
asc all exact nonzero powers of two (non-127 present); plan 171/171/170,
whole record 5,849,216 / D5 5,849,088.

## 3. Persistent lease vs full-copy checked (same order/counts/wire/outputs/state)

Per case both arms equal: `rows`, `slots`(validated twice), `meta_fields`,
`asc_words=224/row`, `digest_rows/bytes`, `route_checks`, `part_mul/add`,
`wire_bytes`, `latent_bytes`, 6 stage FNV (`latent,normed,routed,shared,streams,
read`), `dest_fnv`, `state_fnv` (table gen/digest + D5 gen/digest/expert +
3 dest readers + active leases=0). Sample T8: outputs
`latent=d4293155c15469bd normed=a347828e0a9bc5f0 routed=3fb1ecfac579e087
shared=53d50a81180551f5 streams=a9ec57f7c0260447 read=2bbbaed5bb9f851d`,
dest `60cfe774444771d6`, state `4134dc685e95d1cd`; wire 147,456 B, latent
49,152 B, digest 32 rows / 187,172,864 B, `part_mul=24,576`.

| case | copy extra B | peak snap B | peak lease meta B | lease table/d5 acq | copy table acq | stalls lease/copy |
|---|---:|---:|---:|---:|---:|---:|
| T1_disjoint | 23,408,896 | 23,396,608 | 832 | 8/4 | 2/0 | 0/0 (probe on T2) |
| T2_disjoint | 46,817,792 | 46,793,216 | 1,664 | 16/8 | 4/0 | 0/0 |
| T2_shared | 46,817,792 | 46,793,216 | 1,232 | 10/8 | 2/0 | **2/0** |
| T8_mixed | 187,271,168 | 187,172,864 | 4,200 | 49/32 | 11/0 | 0/0 |

`copy_bytes = slots*(kRec+kD5Rec+N*4)` exact; persistent copies 0. Lease meta =
live `Lease/Lease5 + 16B/key` upper bound. Rank-busy probe equal per window.
Release-stall probe (T2_shared fresh runner: stage B gen2 commit + D5 zeroize/load):
persistent blocked both (`Busy`+0x7200) = 2, copy commits/reloads = 0; both
rank-busy launch = 1. Total copy across 4 cases 304,315,648 B.

## 4. Negative / edge results (all executed, `results.txt`)
- tag swapped_expert -> `swapped_expert`; wrong_layer -> `wrong_layer`; wrong_owner
  -> `wrong_owner`; wslot/token/rec mismatch -> `route_mismatch`; epoch tag ->
  `stale_completion`. Wire wrong layer -> `wrong_layer`; real Runner key{11,8} bind
  rejected at init.
- **Legacy ambiguity demonstrated:** `RowStamp=48B`, `D5Stamp=48B`, `has_layer=0`;
  a layer=11 tag passes key11 stamp-only check (`key11_ok=1`) while adapter
  key10 rejects `wrong_layer`; mutant `layer_guard_off` goes red.
- swapped record between flights -> `stale_gen` detail 4 (full_scan digest/rank);
  naive y-row pointer swap (tags valid) -> `read_changed=1` (5611/5620/11264
  words by compiler/model) = y content itself not tagged (gap below).
- consumer gate: bad slot tag -> `tail_published=0`; mutant `consumer_gate_off`
  turns it red (`FAIL [neg] checked residual consumer rejects bad slot tag`).
- stale completion old epoch: `EpochRejected`, flight leases intact (10 active),
  then proper drain exact. Stale gen lease copies `gen^=1` -> `StaleLease` table+d5.
- failure after partial publication: rank0 pending (nothing in dest), last rank
  stream_err=7 -> `Invalid`, all dest sentinel, pins released once, refill exact;
  consumer state unchanged.
- invalid scale: asc 0 / +inf / 1.5 -> JStatus Scale prelaunch, zero pub, leases 0;
  consumer with valid plan+`producer_err=kScale` returns `kScale` with empty out.
- **Old generation retained across reuse:** gen1 record bytes (5,849,216 B) kept
  across gen2 commit; commit B/D5 reload blocked while leased (2 stalls); gen2
  B refill exact oracleB, read differs (`ac311a06f448fe18` -> `375e5e5d65e41600`);
  old table/d5 lease copies `lease_invalid` after release (active copies with `gen^=1` return `stale_lease`); rollback restores
  gen1 bytes memcmp exact, reload A -> refill read returns `ac311a06f448fe18`
  and dest exact oracleA.

## 5. Cost / gaps / next
- L3 single-thread host only; no device/wire-dtype/GEMM order, no real 110 GB
  payload, no target timing. Arithmetic is ME16/ME14 frozen; D295 does not infer
  native parity from generated data (ME17 owns arithmetic).
- y-row swap witness is a guard gap only if kernel row order/stamp binding is
  violated without D204/D5 bind: bind checks rec/rank/gslot; our tags don't hash y.
  Native check: e224 kernel writes `bufs.y[s]` keyed by RowStamp s; keep bind stamp.
- T8 snapshot peak is one window because copy frees per-flight snapshot after
  extract; without free total 374 MB (would approach 650 cap). Peak lease meta T8
  4,200 B vs 187 MB copy.
- Named next for Coordinator E: replace d281 `build_partials` with
  `d295_adapter` tags/pins in `d281.cpp`; run 3-rank device e224 replay with real
  M spans + D245 layer7 FFN write (`post elem0 0xbfe7/0xbfe8` seam), compare the
  same stage FNVs/state/counts and lease/hold stalls, then pair review. D246 sparse
  boundary untouched (D245/D246 inputs read for layer5/layer7 context only).
- No tracked/global/input edits; scratch removed; no commits.

## Files
`PLAN.md`, `d295_adapter.hpp`, `d295.cpp`, `d295_main.cpp`, `run.sh`,
`inputs.sha256` (40 cycle-relative pins), `results.txt`, `results_clang.txt`,
`time.txt`, `REPORT.md`, `manifest.sha256`.
