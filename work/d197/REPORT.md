# d197 · distinctly cheaper fork state path for ONE fork, TWO children

**Assignment:** D197, core 5, work dir `work/d197`. Inputs: V = `review/reference-v8/kernels`,
Q/ma13 = `review/cycle/compare-v1/ma13`. Dev CPU only, synthetic words, no device/model/network,
no engine edits, nothing committed. Source hashes are pinned in `inputs.sha256` and checked
before and after each `run.sh`.

**Decision.** The fork state path is buildable and exact on CPU: journal only the
sibling-private suffix at V's actual journal offsets (first touch per ring slot, at most one
ring buffer), keep the common prefix untouched, snapshot/allocate pages by position span,
compute each child's compressed-state and compressed-page suffix privately, and promote exactly
one child's state with slot-granular writes. Against a serial reference it is bit-exact on
**40/40** matrix states and **12/12** worst-case runs at S=127 and S=287 (R=575), while V's
contiguous rollback fails **40/40** (abs-pos-fixed) and **38/40** (actual row-pos) states. At
S=287 it cuts measured moved state-path bytes **2.62x** (full accept, 56,568,244 -> 21,586,876)
and **2.05x** (first reject), journal bytes **4.49x**, comp state-path bytes up to **193x**
(including replay; save-only 95.8x), D2D copies **2 -> 0**, and state-path launches **12-14 ->
3-5**. No elapsed inference speed is claimed; no engine edits were made.

## 1. V state path read from source

| Item | V source | Value / behaviour |
|---|---|---|
| geometry | `runtime_internal.hpp:40,45,56,110,123,124,130,136,137` | 40 layers, 128 window, 528 B/row, 576 spec rows, 512 drafts, 513 max rows, 256 slots, 512 kv dim, 576 comp rows, 8192 page table stride |
| ring | `runtime_internal.hpp:292`; `runtime_ops.hip:1446-1460` | `kSpecSnapWinBytes=40*128*528=2,703,360 B/slot`; `decode_update` saves displaced slot to journal before write |
| journal | `runtime_internal.hpp:293`; `runtime_ops.hip:999-1009,1216-1223` | `kJournalBytes=40*576*528=12,165,120 B`; layout `[layer][576][528]`, offset `(layer*576+row)*528`; row-indexed, saves value displaced by that row |
| spec_snap | `runtime_internal.hpp:294-308`; `workspace.cpp:141` | `kSpecSnapCompBytes=24,576`; per-slot comp snapshot at `kJournalBytes+slot_index*24,576`; `kSpecSnapCompSaveOff=align256(...)=18,456,576`; comp-save row buffers; `kSpecSnapBytes=25,534,464`, allocated once |
| comp state | `runtime_internal.hpp:1359`; `runtime_ops.hip:812-846` | `[slots][3 compressors][2 parity][2 kv/gate][512]`; `k_compress_step` writes state only from the last `min(rows,2)` rows at parity `(start_pos+r)&1` |
| comp step save/replay | `forward.cpp:884-900,1167-1215,3244-3260`; `runtime_ops.hip:5216-5223,5283-5287` | pre-step snapshot copy (24,576 B), `spec_comp_save` writes raw kv/gate for every row (3 x 4096 B/row), rollback copies snapshot back and replays 3 compressors from saved row prefix |
| pages | `halomesh_kernels.h:245-262`; `hip/pages.hpp:11-12,77-90`; `forward.cpp:596-610`; `prefix.cpp:50-55,688-695` | 128-token logical pages, 113,920 B physical page = 320 records, latent at `i*288`, key at `92160+i*68`; half-rate sources use `64*source+(group%64)`, full-rate layer 20 uses `192+pos%128` |
| snapshot / rollback | `forward.cpp:2837-2852,3239-3282`; `runtime_internal.hpp:1671-1676,1697-1700,1710-1728` | `SpecPages(pages,p0,rows)` row span, `valid_rows` row-prefix scalar, `window_restore_span` `pos=p0+row_start+j`, restore clamped `min(rejected,128)`, pages beyond `(p0+valid_rows-1)/kWindow` released, `store_u32` loop over page range; `spec_valid_rows` floors at 1 |
| engram hist | `math.cpp:689-703` | snapshot + replay of valid row tokens through `eng_hist_step` |

The fork exposes three V gaps already named in ma13 (`PLAN.md` G3/G4/G6): the row-indexed
journal records a sibling's value when two writers share a ring slot; rollback retains a row
prefix, not a scattered committed path; `SpecPages` spans rows, not positions. This study closes
those three for one fork into two children and counts the cost.

## 2. New fork state path (implemented in `d197.py`)

Shape: common trunk `T=C+1` rows at depths `0..C` (root = parent anchor + C shared tokens), ONE
fork at depth C into two child chains of `S` sibling-private rows at depths `C+1..C+S`. Total
rows `R = 1+C+2S <= 576`; row order is BFS (`A_j, B_j`). The committed winner path is a
contiguous position prefix `[p0, p0+kept)` but scattered in row space.

1. **Journal only sibling-private suffix.** During evaluation only the 2S sibling rows are
   written to the ring; trunk/common rows are deferred until promotion. Before first write to a
   ring slot, save its 40 layer slices once to `spec_snap` at V's real offset
   `(layer*576 + jrow)*528`, `jrow` = first-touch suffix depth index (0..127). Entry count is
   `min(S,128)`, so bytes are `min(S,128)*40*528` and depend on S only, never on trunk length C.
   At S=287 the journal is exactly one ring buffer: 2,703,360 B (V: 12,144,000 B).
2. **Private compressed state.** Parent `comp_state` is never modified during evaluation. Each
   child's suffix state is computed from the last row of each parity into reused fork scratch in
   the freed `spec_comp_save` region; A12 proves this equals literal `k_compress_step` over rows
   0..8 and starts 0/1/125/127. No pre-step snapshot copy, no per-row `spec_comp_save`, no replay
   launches. Promotion writes only the touched parity slices of the committed path (0 B for
   kept=0, 12,288 B for kept=1, 24,576 B for kept>=2).
3. **Private compressed page records.** Pages are allocated once for the position span
   `[p0, p0+C+S]`; page-table snapshot uses that position span (fixes G6; no OOB read). Before
   the first sibling write to a 356-byte record (288 latent + 68 key) its pre-step bytes are
   journaled once in the reused region (`min` touched records x 356 B). Promotion writes
   committed trunk records + winner committed suffix records, restores uncommitted suffix
   records for live pages, releases only newly allocated pages with no committed position, and
   calls `store_u32` only for changed pages.
4. **Promote exactly one child; never overwrite common prefix.** Slot-granular ring promotion
   writes each affected ring slot once: desired owner = latest committed position in
   `[p0, p0+kept)` mapping to that slot, else restore pre-step bytes from the journal. Only
   prefix positions `< p0` are common; while `kept<=127` their live ring slots, all prefix page
   entries and all prefix completed records stay byte-identical (checked per case). Trunk ring
   and page writes happen once at promotion, never per sibling; only winner tokens enter
   `pos_tokens`/`emitted_tokens`/`eng_hist`; `kept=0` (cancel or all rejected) writes nothing
   and equals the parent state exactly.
5. **Per-step lifetime.** `spec_snap` (25,534,464 B) and fork scratch persist across steps;
   `begin_step()` resets ring/record ownership maps. Matrix arms run back-to-back over the same
   dirty workspace and D4/D8 prove stale bytes/maps are ignored; D4 also shows retaining the map
   corrupts four ring slots (160 layer slices).

Comparator: V contiguous baseline at actual row-pos (`pos=p0+row_start+j`) and an
abs-pos-corrected variant (writes/restores at `abs_pos` but keeps row-indexed journal,
row-prefix valid_rows, row-span `SpecPages`, row-prefix comp replay) to isolate sibling
journal corruption from G1 row=pos. Reference: clone parent and append committed path positions
serially with the same V rules and synthetic words. State equality compares full ring bytes,
comp_state bytes, 8192-entry pages and page_table_dev, live page payload records, eng_hist,
pos_tokens, emitted_tokens, processed, emitted, anchor, finished.

## 3. Exactness and adverse cases (40/40 new states exact; 31/31 checks pass)

Matrix (`p0=200 C=1 S=4`, both winners A/B): `first_reject` kept=2, `last_reject` kept=5,
`full_accept` kept=6, `eos_trunk` kept=2, `eos_first_suffix` kept=3, `trunk_mid_reject` kept=1;
page seams `p0 in {120,126,127,128,255,256}` with first/last rejection; `cancellation` and
`all_lost` both kept=0 (cancel path vs verify-reject path; V's `spec_valid_rows` floor=1 is
shown to advance processed by one with zero emitted and mismatched pos_tokens).

- New scattered path: **0 mismatches** in all 40 states; winner-only tokens confirmed; prefix
  eval/final invariants hold in 40/40; kept=0 equals parent exactly.
- V contiguous row-pos baseline: **38/40 mismatch**; agrees only at `seam126_first_reject` (2/40
  states, both winners) where the kept rows are the trunk prefix and every rejected suffix write
  lands in a newly allocated page that row-span rollback releases. Everywhere else it fails in
  ring, comp_state, eng_hist, pos_tokens, and/or page payload.
- V contiguous abs-pos baseline: **40/40 mismatch** (sibling overwrite + row-prefix valid_rows +
  row-prefix comp replay + unrestored page records).
- Seams: new path allocates/releases only pages in the position span and updates only changed
  entries; at p0=120 the V row span over-allocates+releases page1 and launches 6 vs new 1; at
  p0=126 new launches 3 (ring scatter + page1 alloc + release) vs V 6. Sweeping all 1,048,576
  starts, V's row span (R=10) exceeds position span (L+1=6) at 32,768 positions and reads past
  the 8192-page table at 9 positions.
- EOS: committed path stops inclusive at the EOS token, finished=true, exact vs reference; no
  token after EOS is appended.

## 4. Disproofs / negative controls (all detected)

- **Sibling overwrite (D1/D2/D3).** With abs-pos-corrected V, at p0=200 C=1 S=4, sibling rows
  A0(row 2) and B0(row 3) both write position 202. V's journal row 3 layer 0 equals A's 528-byte
  row and does **not** equal the pre-step ring slot: the displaced common value is gone. The new
  path's first-touch journal row 0 equals the pre-step bytes, not A or B, and promotion of A
  after B wrote has 0 leaked B slots in all 4 suffix depths.
- **Common-prefix overwrite (D5).** Restoring suffix journal at `p0+jrow` instead of the
  suffix slot (ignoring C) corrupts 240 ring layer slices (6 slots) including committed trunk;
  normal path exact.
- **Stale per-step reuse (D4/D8).** A stale journal map with sentinel journal bytes produces
  160 mismatched ring layer slices; clean reset exact; 3 consecutive fork steps on dirty
  workspace exact.
- **V floor bug (D7).** `spec_valid_rows(R,0)=1` yields processed 201 vs 200 with emitted tokens
  unchanged and pos_tokens length 201 vs 200.

## 5. Counted cost — bytes, copies, launches

Counters are actual synthetic bytes written/read by this CPU model (synthetic values, V
element widths) and count operations, not elapsed time. "moved" = all counted writes + reads.
Launches = ring restore/scatter + comp replay + `store_u32`; ring/CAS/comp writes during layer
compute are fused and counted as bytes, not extra launches. Base table (p0=200 C=1 S=4, winner
A; winner B identical cost because promotion writes affected slots deterministically):

| case | kept | V jSave B | V ring W B | V comp B | V pgRec B | V copies | V launches | V moved B | New jSave B | New ringW B | New comp B | New pgRec B | New copies | New launches | New moved B | moved ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_reject | 2 | 211,200 | 380,160 | 245,760 | 8,900 | 2 | 4 | 1,226,184 | 84,480 | 295,680 | 73,728 | 16,020 | 0 | 1 | 645,992 | 1.90x |
| last_reject | 5 | 211,200 | 316,800 | 307,200 | 8,900 | 2 | 4 | 1,160,904 | 84,480 | 295,680 | 73,728 | 16,020 | 0 | 1 | 580,496 | 2.00x |
| full_accept | 6 | 211,200 | 295,680 | 344,064 | 8,900 | 2 | 4 | 1,155,528 | 84,480 | 295,680 | 73,728 | 16,020 | 0 | 1 | 557,952 | 2.07x |
| eos_trunk | 2 | 211,200 | 380,160 | 245,760 | 8,900 | 2 | 4 | 1,226,184 | 84,480 | 295,680 | 73,728 | 16,020 | 0 | 1 | 645,992 | 1.90x |
| eos_first_suffix | 3 | 211,200 | 359,040 | 258,048 | 8,900 | 2 | 4 | 1,196,232 | 84,480 | 295,680 | 73,728 | 16,020 | 0 | 1 | 624,516 | 1.92x |
| trunk_mid_reject | 1 | 211,200 | 401,280 | 196,608 | 8,900 | 2 | 4 | 1,219,272 | 84,480 | 274,560 | 61,440 | 14,596 | 0 | 1 | 611,160 | 2.00x |
| cancellation | 0 | 211,200 | 422,400 | 172,032 | 8,900 | 2 | 1 | 1,236,936 | 84,480 | 253,440 | 49,152 | 14,240 | 0 | 1 | 577,396 | 2.14x |
| all_lost | 0 | 211,200 | 422,400 | 172,032 | 8,900 | 2 | 1 | 1,236,936 | 84,480 | 253,440 | 49,152 | 14,240 | 0 | 1 | 577,396 | 2.14x |

Trunk-length sweep (`S=4`, `p0=200`, full_accept): journal bytes are 84,480 B for C=0,1,2
while V grows 190,080 / 211,200 / 232,320 B (2.25x / 2.50x / 2.75x), so only sibling-private
suffix is paid for. All C sweep new states exact; V exact false for all.

Worst-case measured (winner A; winner B identical) and analytic:

| shape | kept | new jSave | new ringW | new compW | new pgRec | new copies/launches | new moved | V jSave | V ringW | V compW | V copies/launches | V moved | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S=127 R=255 | 128 | 2,682,240 | 8,067,840 | 73,728 | 454,612 | 0 / 2 | 14,074,232 | 5,385,600 | 8,067,840 | 6,352,896 | 2 / 7 | 28,101,672 | yes / V no |
| S=287 R=575 | 288 | 2,703,360 | 14,826,240 | 73,728 | 1,024,212 | 0 / 3 | 21,586,876 | 12,144,000 | 14,847,360 | 14,217,216 | 2 / 12 | 56,568,244 | yes / V no |
| S=287 R=575 all_lost | 0 | 2,703,360 | 14,826,240 | 49,152 | 817,376 | 0 / 5 | 24,108,308 | 12,144,000 | 14,847,360 | 7,114,752 | 2 / 11 | 49,465,780 | yes / V no |
| S=287 R=575 first_reject | 1 | 2,703,360 | 14,826,240 | 61,440 | 817,732 | 0 / 5 | 24,099,832 | 12,144,000 | 14,847,360 | 7,139,328 | 2 / 14 | 49,490,356 | yes / V no |

Worst-case bounds (L1 formulas agree with the S=287 run): R=575; V journal 12,144,000 B vs new
2,703,360 B = 4.49x; V comp save-only 7,065,600 B vs new eval+promote 73,728 B = 95.8x (with V
replay/state/pairs bound 14,217,216 B -> 192.8x); fork record journal max 722 records x 356 B =
257,032 B (measured 719 records at S=287) <= 524,288 B reserved; whole-page COW for two
children over 3 pages = 683,520 B, 2.66x the record journal before considering shared prefix
page preservation. Ring writes are essentially unchanged in the worst case (14,847,360 vs
14,826,240 B, 1.001x) because both paths still write two sibling rows per suffix position and
promotion/restore touches all 128 slots; savings are concentrated in journal, comp state,
copies/launches and avoiding whole-page copies. New page-record bytes are higher than V's
because V leaves compressed records dirty and does not restore them (the source of V's
mismatch); new journals/restores only touched 356 B records and never copies a 113,920 B page
for the common prefix.

## 6. Hypothesis vs rival, conditions, negative results, limits

- **Hypothesis:** for one fork, two children, paying journal only for the sibling-private suffix
  (once per ring slot first touch), private compressed-state deltas, private page-record journal
  and position-span page handling, then promoting one winner with slot-granular writes, is exact
  and cheaper than V's row-indexed contiguous path.
- **Rival 1 (V path):** cheaper per step only because it declines to journal/restore page-record
  contents, does not re-scatter winner rows, and replays row-order comp rows; it is not exact for
  forks (40/40 abs-pos, 38/40 row-pos mismatch).
- **Rival 2 (whole-page COW per child):** 2 x pages x 113,920 B; at S=287 two children over 3
  pages = 683,520 B vs new record journal 257,032 B and also would copy shared common-prefix
  page bytes unnecessarily. For a suffix that fills an entire page, record journal (128 tokens x
  890 B/token = one page) is comparable to one page copy but still avoids copying the common
  prefix portion and the second child page copy.
- **Conditions for total gain:** measured counts are state-path only. Whole-step speed gain
  conditional on exposure f, state-path speedup s, and added overhead h is
  `1/(1-f+f/s+h)` with fixed overlap; f and device s/h are unmeasured here. The path must be
  wired into V's spec verify and target kernels with native weights before any speed claim;
  the state path also adds page-record journal writes (base 16,020 B vs V 8,900 B) that must be
  fused into page-pack to avoid extra launches. Without integration, this remains L1 math +
  L2 simulation + L3 host prototype only.
- **Negative results kept:** V row-pos matches on 2/40 states (`seam126_first_reject`) and those
  are explained, not hidden; ring writes are not a material worst-case saving; new page-record
  bytes exceed V's because exactness requires journaling/restoring records V ignores; comp state
  evaluation clone/write cost in this prototype is 2 x 24,576 B scratch writes per fork (could be
  represented as parity overlays to remove the clone; not needed for the win).
- **Unknowns / not verified:** no device kernels, no actual V execution, no timing, no real
  weights or target distributions, no multi-fork/tree generalisation beyond one fork two chains,
  no queue/concurrency or sync-count model, top_p/branching unrelated. Synthetic page pool
  zero-fills pages on acquire; real V does not zero but unwritten record bytes are never read;
  exactness comparison covers all live page payload records with this documented synthetic rule.
- **Evidence level:** L1 math + L2 simulation + L3 host prototype. Not L4.
- **Next consumer:** coordinator A / engine state-path implementer. Smallest next implementation
  if authorized: device-side position-indexed suffix journal (same `spec_snap` offsets), per-child
  private comp parity slices, suffix page-record journal in the freed comp-save region, and a
  slot-granular scatter promotion in place of `window_restore_span`/row-prefix rollback; keep V
  unchanged as fallback.

## 7. Reproduce and artifacts

```
cd work/d197 && ./run.sh
```

Runs on core 5 under `flock -x .../review/cycle/limits/5 taskset -c 5`, `ulimit -c 0 -f 16384`
(or the current hard cap when 16384 cannot be raised in a child shell), `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=$PWD`. Checks `inputs.sha256` before and after; writes
`results.txt`; writes `manifest.sha256`. Exit 0 with `CHECKS total=31 failures=0`
(`result_sha256=7c6ca69e231be2dbb155bba2523bce7e4667bab37f0ba7833eaad7017cf91ead` for that
run; two consecutive runs are byte-identical). Measured dev-CPU process max RSS is 128,744 KiB
(within the 450/650 MiB caps); script wall time is ~2.1 s and is not inference speed. No files
are created outside `work/d197`.

Artifacts: `PLAN.md`, `REPORT.md`, `d197.py`, `run.sh`, `results.txt`, `inputs.sha256`,
`manifest.sha256`.

Cleanup: no temp scripts, servers, containers, or external state; `run.sh` removes
`__pycache__`; inputs untouched. `inputs.sha256` pins the 11 V files and 6 Q/ma13 files read.
