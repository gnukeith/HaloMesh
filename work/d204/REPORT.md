# D204 REPORT — route -> published record -> D182 slot join (CPU proof)

**Verdict: PASS.** One header adapter (`d204_join.hpp`, namespace `d204`)
joins the actual `d185::Table/Tx`, `d187::Plan/WindowPlan/RankPlan`, and
`hm_w2p::Planner` records without touching inputs. 10,777 checks ×
g++/clang++/ASan+UBSan; 6/6 mutants killed; payload 35,094,528 B; max RSS
365,512/365,452/394,896 KiB (<650 MiB); scratch after builds 8,176 KiB
(+34,272 KiB payload during run = 42,448 KiB <64 MiB). Evidence L1 source/math
+ L3 host synthetic bytes; device parity not claimed.

Artifacts in `work/d204`: `PLAN.md`, `d204_join.hpp`, `test_d204.cpp`,
`run.sh`, `inputs.sha256`, `results.txt`, `manifest.sha256`, `REPORT.md`.
Reproduce: `CORE=4 bash work/d204/run.sh` (checks d185/d182/d187/e224
manifests + 8 input hashes, 3 builds/tests, 6 mutants; ~78 s). No tracked edit.

## 1. Minimal interface (what E wires per rank/layer block)

```
Join::Cfg{loader, table, LayerKey{layer,group}, rank, capacity, arena, arena_bytes, Fast8}
open(cfg)                  // D182 Planner::open + bind (all 512 spans, owner 171/171/170)
bind_window(win, block_id, WindowBinding&)   // validate RankPlan, resolve Table slots,
                                             // seal planner rows via Planner::load; stamp
                                             // {s,z,expert,local_rec,wslot,gslot,gen,ptr,digest}
fill_batch(binding, win, act_by_wslot, StepBufs&)  // masks=union_mask[z], asc=1, y sentinel
begin_step(binding, win, bufs, Launch&)    // precheck(136B/row) + D182 begin(1024B/row)
sim_rows(Launch,geom) / stub_rows(Launch)  // exact d187 w2_record_slot / 6KB-row timing stub
drain_step(epoch,stream_err,binding,win)   // D182 complete + postcheck(136B/row) -> gate
cancel(epoch); gather_rows(binding, y_rows, y_global); planner() accessors
```

Owned by D204 **only**: row-map equality (`window.experts` z asc/entries asc
vs `ranks[r].launch_{z,wslot,gslot,rec}`), ownership/`local_rec=(expert-start)`
171/171/170, `Table::slot(rank,bi,expert)` generation/pointer/digest identity,
D182 slot sync (`load` + 5,849,216 B `memcmp` == D185 record; reuse when
expert+digest match), pre/post checks and `gate = complete.ok && y_ready &&
post.ok`. Output array/epoch only written when gate true.

**Capacity note for E:** planner arena is launch-row ordered (kernel
`lay + y*5,849,216`); `capacity >= max rows per rank` (`S=40` win4 worst 40
rows = 233,968,640 B/rank; win8 `S<=80` worst 467,900,288 B/rank). Changing
row order/set re-seals changed rows via D182 `load` (47.2 MB logical HMNL
load/expert, 1-time seal `memcmp` +5.85 MB); steady same-window step is hot
check only.

## 2. Proofs (expected == observed, `results.txt`)

| Case | Witness / check | Observed |
|---|---|---|
| Boundary ranks | route [170,171,341,342], S=4 | rank rows 1/2/1; `170→r0/l170 171→r1/l0 341→r1/l170 342→r2/l0`; recs `(170<<16)|0,(0<<16)|1,(170<<16)|2,(0<<16)|3`; grid 24×S, block 256, shared 2048; y == per-row oracle bits, scatter == slot-order inverse |
| Duplicate route | M=4 topk=6 all 6 experts, S=24 | U=6, C=4 each, dup_routes 18, rows 8/8/8; 4 rows share ptr/gen/digest/mask; seals 8/7/7 (boundary slots reused); y per slot + tokens bit-exact |
| 2-record inversion (table) | swap `Slot.rec` `(r0,e0)↔(r0,e170)`; both `validate_record(deep=true)` pass; gens same | `begin_step` → **DigestMismatch** row1, no epoch, sentinel out unchanged; fresh bind → **SealMismatch**; restore ok |
| 2-record inversion (arena) | swap planner rows 0/1 bytes; both deep-valid; naive `Planner::begin`+replay | naive launches: 2/2 rows differ from oracle (`REFUTE naive_arena_swap rows_diff=2`); proper join → **ArenaMismatch**, no epoch; D182 verify_slot/header would pass |
| Stale pub | mutate one weight byte e170, Tx gen1→2+finalize (old ptr freed) | **StalePublication** before ptr deref (ASan clean), detail row1; rebind gen2 reloads digest, output == new oracle |
| Mid-flight stale | begin gen stamps; Tx commit new gen e0; complete | complete Ok/y_ready, post → StalePublication, gate false, sentinel out, counts/planner preserved |
| Gen rollback | stamp gen2; commit gen3; `tx.rollback()` restores gen2 ptr/gen/digest | ABA exact state accepted & output exact; stamp gen3 vs rollback→gen2 → **StalePublication**; rebind gen2 works |
| Wrong rank | `er.rank`/`local_rec` lie; header rank 0→1 + CRC recompute (deep-valid r1); rank0 170-body in r1 slot171 re-signed rank1; count swap 171↔170 | **Rank** (owner/local), **Rank** (header), **SealMismatch/DigestMismatch** cross-rank, **Partition**; counts 171/171/170 + boundary gens/ptrs preserved |
| Cancellation | begin, `cancel(epoch)` (idempotent), kernel ran, drain | Cancelled, y_ready=0, gate=0, sentinel out, slots Ready/not faulted, next win bit-exact; wrong epoch Epoch, idle State; cancel+stream err → Launch fault, recover blocked until all Dirty zeroized then exact; kernel err 4 → Scale fault/recover exact |
| Counts invariant | snapshots every failure path | owned 171/171/170, 512 total, published=6, boundary slot gen/ptr published, plan rows 1/2/1, planner resident same |
| Edges | unpublished e85, block 9, rec/wslot/order drift, live plan drift, corrupt magic/version, scale255 at D182 seal, empty ranks rows0, rows>capacity(4>2), capacity0 | Unpublished, BadArg, RowDrift, Header, **Scale** at load, single-rank exact, Capacity/warn-free rejects |

HMNL header has no expert id: identity is `(rank,local_rec)` table/slot index
+ loader-sealed digest (`rec+64`) captured in `RowStamp`; `d185::validate_record`
deep-valid swaps still fail on digest; `hm_w2p::hmnl_header_ok` 128B CRC/rank/
dims/stride is re-parsed in Join and again in D182 `begin` (asc 896 B/row).

## 3. Price per step vs 5,849,216-byte full scan

Exact logical record bytes/row: join pre 128 hdr + 8 arena digest = **136**;
post **136**; D182 `begin` 128 hdr + 896 asc = **1,024** → **1,296 B/row**
(+~48 B meta); full scan = 128 hdr + FNV64 over 5,849,088 body = **5,849,216**
→ **4,513.3× fewer record bytes** (join pre alone 43,009×). S=40 window:
51,840 vs 233,968,640 B. Full-scan rival reads each slot once per step (U=5
unique runs alternative would be 5×5.85 MB; per-row is stronger baseline).

Measured L3 host, one core 4, no warmup/exclusion; hot loop = 3 ranks
fill/masks/act ready, per step precheck+begin+`stub_rows`(6KB/row write)+
complete+postcheck+gather(6KB/row)+`scatter_inverse`(8×5×1536)+pub-copy;
full loop adds `full_scan` header+FNV per row. S=1 = join pre/post+begin+
complete only (no y write/interp):

| build | S=40 hot ns | S=40 full ns | S=40 ns ratio | S=1 hot ns | S=1 full ns | S=1 verify_slot ns | S=1 ns ratio (full / verify) | RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| g++ 16.2.1 -O3 | 117,469 | 181,358,123 | **1,544×** | 2,694 | 4,523,010 | 4,608,436 | 1,679× / 1,710× | 365,512 |
| clang 23.1.8 -O3 | 51,588 | 180,455,906 | **3,498×** | 1,070 | 4,507,129 | 4,545,628 | 4,211× / 4,247× | 365,452 |
| clang ASan+UBSan | 354,002 | 181,227,638 | 512× | 2,979 | 4,514,095 | 4,672,869 | 1,516× / 1,569× | 394,896 |

Hot S=40 = 40 rows ×1,296 = 51,840 B record checks; curve slope is O(S);
single-record ratio is CPU CRC/FNV bound (FNV ~1.3 GB/s → 4.5 ms). No device
timing/overlap claim; gfx1151 kernel read ceiling 5.85 MB/row dwarfs host
checks (same 4,513× record-byte ratio vs one record; host ns << device record
fetch expected but unmeasured).

## 4. Negative controls (run.sh, all named markers hit)

- `arena_digest_off` → `FAIL [inversion] arena inversion rejected ArenaMismatch`
- `gen_off` → `FAIL [stale] stale publication rejected`
- `post_off` → `FAIL [stale] post-check stale`
- `owner_off` → `FAIL [wrong_rank] wrong-rank owner (er.rank) rejected`
- `cancel_publishes` → `FAIL [cancel] cancel gate false`
- `table_digest_off` → `FAIL [inversion] table inversion rejected DigestMismatch`

Naive witness in permanent test: `Planner::begin` after valid/valid arena
swap succeeds, replay differs 2/2 rows (`REFUTE naive_arena_swap`) — a launch
accepting that wrong record refutes the join, so digest precheck+gate are
load-bearing.

## 5. Failure cost / unknowns / next

- Stale/digest/cancel/error rejection cost = O(rows) checks (pre abort before
  D182 begin; mid-flight post after complete; no record body read); late
  detection only blocks publication, never writes destination; dirty recovery
  costs zeroize 5.85 MB/row + reseal 47.2 MB logical/row.
- Seal/load cost excluded from steady hot numbers: D182 load + 5.85 MB memcmp
  per first seal; reorder re-seal per changed row. No body scan hot (same
  D182 boundary: body flip without header digest change accepted hot, caught
  by `verify_slot`; header CRC/rank/dims/digest catches swaps).
- Digests are FNV64 header fields; collision not modeled (matches D182/D168).
  Table/planner mutation modeled sequentially; no atomics/threading, no D5,
  no real weights/HIP/gfx1151, no auto-select of capacity. Route rows assume
  single window per binding; multi-window needs rebind (or 2 window slots).
- **Next named test (Coordinator E):** cross-build Fast8 `<224>` with
  `Launch` from `begin_step` on 3 ranks, compare device y/gather/inverse to
  `oracle_y` (same act/asc/union masks), inject mid-flight publish/cancel, and
  size planner capacity=max rank rows (win4 ≤40, win8 ≤80).
