# C12 fresh independent review: row-zero shared page descriptor

Disposition: **ACCEPT / approve** for merge. No blocking correctness, lifetime,
bounds, alias or arithmetic defect found in the four patched files. Two minor
permanent-test gaps and one scope note remain (below). Host-only review: no HIP
device, runtime forward, or timing run.

## 1. Pinned identity and verification

- `pinned/c12/manifest.sha256` SHA256:
  `59bb403b5e1fb14484e2e65a38b2b609c568a092462a2703af5317056ef13fe9`
- `pinned/c12/candidate.patch` SHA256:
  `b765b45a3a2808be0e8a17ea346c430c932e7fd295bebd9bf518a31ec0099766`
- `sha256sum -c manifest.sha256`: 253 entries, **253 OK**, exit 0.
- Source SHA256:
  - `candidate/hip/index.hip` `7298e52a0f18ee25536d31176c9183d55787c87a28ba0409e6f98145c492ba8c`
  - `candidate/include/halomesh_kernels.h` `d4bd9a05848d24a6c304c92a6f6ae6d2c3f42bbc42062da052b16c3b8cd61c9b`
  - `candidate/runtime/src/forward.cpp` `ae827a15a9da1f0770837f839596434e277ccc2b7ca296bbdcad4e078a70d673`
  - `candidate/tests/test_v16.cpp` `3abddbb45deb7d1153ffd587a02ba893cd7d5f32072415d003b9ac6b35c55bf7`
- `apply.log`: only `hip/index.hip`, `include/halomesh_kernels.h`,
  `runtime/src/forward.cpp`, `tests/test_v16.cpp`.
- Host syntax check of pinned `tests/test_v16.cpp` with the host compiler:
  exit 0, no warnings:
  `g++ -std=c++20 -fsyntax-only -Wall -Wextra -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=0 -I candidate/include -I candidate/tests candidate/tests/test_v16.cpp`
  (`work/d114/syntax_test_v16.log` was empty; log removed after recording).

## 2. Answer: yes for every newly dispatched case

Dispatch is `shared = !batch && !compact && plan.slots.size()==1 &&
plan.slots.front().kind==1` (`forward.cpp:671`), table =
`page_table_dev + slot*kPageTableStride` (`:672`), `ip.pages.table_stride=stride`
(`:687`). Enumerated in `work/d114/result.txt`:

| Case | shared? | Why all rows share row 0 |
|---|---:|---|
| L2/8/14 dense prefill (`cr=2`, source 2/8/14, ratio 2) | 1 | one plan slot `kind=1`; runs builder groups all contiguous rows per `slot_index` (`forward.cpp:2822-2840`); `slot=run.seqslot` (`:1309-1310`) |
| L20 candidates layer (`cr=1`, source 20, `sel.block_ids`) | 1 | same plan slot; `candidates=true` is block_ids output, `ip.candidates` null; wrapper only rejects `p.candidates`/`candidate_ids` (`index.hip:816-818`) |
| ordered/YOCO serial second tile | 1 | slice carries same `seqslot` (`:1869-1875`); table row same |
| non-`e.pipe` single prefill | 1 | `ensure_pages(p0,cnt)` (`:1258-1260`) precedes `index_queries` (`:1307-1311`) on the same stream |
| `dual_prefill` (pingpong, single kind-1) | 1 | `ensure_pages(run.p0,run.count)` once (`:2023`), event `start` on A (`:2027`) before B wait (`:2028`); both lanes only read row 0 |
| distributed index (`dist_idx::eligible`, single slot prefill) | 1 | `slot` forwarded (`:768`); each rank's own local row0 table; own row slice via `row_first`; `ip.q/weights/lengths` use `first` (`:681-683`), `sel.*` use `base+first` (`:694,706`) |
| L24/28/32/36 compact | 0 | `compact=true`; `candidate_ids` non-null; still copies per row |
| multi-run (`batch != null`) | 0 | distinct seqslots by construction (`:1101-1105`) |
| single-slot decode / spec verify (`kind=0`) | 0 | predicate `kind==1` only; still copies per row |
| mixed slots | 0 | `slots.size()!=1` |

All three tile bodies honor `Shared`: legacy `:129`, v2 `:261`, dispatch
`:439-442`, launch `:789-791`. `m<=4 -> Rows=4`, `m<=8 -> Rows=8` (legacy),
`m>8 -> Rows=16` (v2); `m=1` uses tile<4> for `_with_maxima` (`:802-804`),
consistent for shared/baseline. `rows==1` fast path (`:777`) is never reached
from `hm_index_iu8_shared_with_maxima` because it passes `query_tile(m,false) >= 4`,
and is identical for `r=0` anyway.

## 3. Lifetime / visibility / scope / alias / bounds

- **Row 0 immutability during the shared launch**: all `page_table_dev` writers
  found: `seq_lookup` memset (`engine.cpp:888`, e.stream), `restore_prefix` H2D
  (`prefix.cpp:786`, e.stream), `ensure_pages` `k_store_u32` (`forward.cpp:604`,
  main thread `g_stream=e.stream`), spec rollback (`forward.cpp:3269`, only
  `valid_rows<count` spec decode, kind0 → shared false), scrub (`prefix.cpp:358`,
  fenced/quiesced). No writer inside prefill; `ensure_pages` maps whole run
  before index; later layers find `seq.pages[l]!=UINT32_MAX` and skip stores.
  Dual lane B waits `start` recorded after `ensure_pages`; `done` joins B back to
  A (`forward.cpp:2062-2064`), so next-step seq slot memset/restore on A is
  ordered after B. Ordered splits/CP use A stream only. Graph path excludes
  `kind==1` (`graph_eligible`, `:1653-1657`), so no captured row mutation race.
  No new sync/host wait added.
- **API contract** documented in `halomesh_kernels.h:378-384` (“immutable until
  stream completion”); runtime meets it with event/stream order.
- **Scope/alias arithmetic**: overlap extent uses
  `size_t(table_stride)*(Shared?1u:m)*4` (`index.hip:774`); `bytes =
  size_t(m)*((n+7)/8)*4` (`:766`); no unsigned overflow at m=65535,n=1048576
  (bounds checked `:759`). Shared permits maxima starting at row1+; kernel reads
  only logical `< table_stride` from row0; selector reads only
  logits/lengths/positions/mask/blocks/scratch (never pages table). Runtime
  maxima lives in `tmp_f32`; mask tail `sel.blocks=maxima+blocks` (`:707`) also
  never touches page_table_dev. Test exercices real alias at table row1 and
  guard row (`test_v16.cpp:881-893,810-815`).
- **Bounds/padding/stale/malformed**: 64-key slice cannot cross page (ratio 2 =
  64 rows/page, ratio 1 = 128; `locate` `pages.hpp:80-91`). Partial tiles:
  `col<lengths`, padding `-INF`, newest block pinned via
  `emitted_key(...,len)`. `lengths>n` rejects at `!start` (`:109,252`).
  Absent/OOR row0 `locate` sets `HM_INVALID_ARGUMENT` and zeroes tile length;
  unreachable defect never queried (our harness verifies `len<=logical*rows` is
  `HM_OK`). Row>0 absent/OOR/shifted never read when Shared (GPU `Rest::absent`
  + our poison tests). Nonfinite `scale(255)` (NaN) triggers `reject` on
  reachable `col<lengths` in both bodies; output matches replicated (ours).
- **Selection/(greedy/sampled)**: scores/maxima identical; ties and padding
  verified exact in GPU test (`Keys::tied` :905) and harness (n=513..16385,
  pinned latest block ties).

## 4. Independent CPU differential (source-based)

`work/d114/diff.cpp` includes pinned `hip/pages.hpp`, `hip/selection.hpp`,
`tests/oracle.hpp`; models both `index_tile_legacy` (Rows 4/8) and
`index_tile16_v2`, LDS key base policy, `-INF` padding, `emitted_key`, selection
(rank + mask + block_ids), guard row. Commands:

```
g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off \
  -I$C/include -I$C/hip -I$C/tests diff.cpp -o diff
ulimit -f 16384; taskset -c 10 ./diff > result.txt 2> stderr.txt
```
`C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c12/candidate`.
Result: **checks=1,134,039 failures=0**, stderr empty
(`work/d114/result.txt`, SHA256 `86d35626d0f5864f75d5f4f1ab039f937a9ec90643eb813952c857758e0424af`;
`diff.cpp` `b9db902e3eeb1d2fc33dd6cc5fdbb337c2f2dc87c9a33ae2cc11fbe7d34cfed4`).

Coverage and negative controls:
- Exact sparse fixture: 4 sources × 11 m (1..33, all tile boundaries) × 13 n
  (1..641, partial/full/64-limits) = **572 cases**; shared==oracle==replicated
  bitwise for scores/peaks/tokens/mask/block_ids, err `HM_OK`, guard poison.
- Per-row fixture differs from row0 (absent/OOR/shifted): negative control
  requires shared≠per_row; stale row>0 rewrites leave shared byte-identical;
  wrong-shared across two sequences differs (shows predicate necessity).
- Live row0 remap changes scores to new oracle; absent/OOR row0 rejects
  `HM_INVALID_ARGUMENT`; unreachable defect `HM_OK`; `len>n` rejects both.
- Ties n=513/2049/16385 all sources/m: token order `0..511`, pinned block,
  shared==replicated==oracle.
- Nonfinite: q scale 255 and key scale 255 both `HM_NONFINITE`, identical
  outputs; scale 0 finite/exact; null/misaligned maxima rejected; overlap
  boundary row0 end rejects, row1 start allowed shared / rejected baseline;
  m=65535,n=1048576,stride=8192 extent arithmetic checked.
- No sanitizer run: libasan/libubsan missing in environment; O2 + asserts build
  clean.

## 5. Performance / remaining scope (derived, not timed)

Per full 8192-row single-step prefill, one `table_fill_rows` copy per chunk per
layer (bytes = 8192×stride×4) is eliminated on the 4 dense layers
(2/8/14 cr2, 20 cr1; `denseCh` launches/step saved); compact 4 layers still copy
(`cmp4ch` launches remain, same bytes/layer):

| ctx | stride | dens ch2/ch1 | compact ch | bytes/layer | 4 dense saved | 4 compact still |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 32 | 2/2 | 4 | 1.05 MB | 4.2 MB / 8 launch | 4.2 MB / 16 launch |
| 32768 | 256 | 4/8 | 4 | 8.39 MB | 33.6 MB / 20 | 33.6 MB / 16 |
| 131072 | 1024 | 16/32 | 16 | 33.6 MB | 134.2 MB / 80 | 134.2 MB / 64 |
| 409524 | 3200 | 51/102 | 51 | 104.9 MB | 419.4 MB / 255 | 419.4 MB / 204 |
| 524288 | 4096 | 64/128 | 64 | 134.2 MB | 536.9 MB / 320 | 536.9 MB / 256 |
| 1048576 | 8192 | 128/256 | 128 | 268.4 MB | 1073.7 MB / 640 | 1073.7 MB / 512 |

Exact logits/peaks/selection; no extra speculation/bytes. Expected standalone
prefill gain small (sub-percent at mid context, a few ms at 1M for the 8192
chunk; measure on gfx1151 before claiming more); compile/code footprint tiny; no
HIP graph change.

## 6. Findings / gaps (non-blocking unless marked)

1. **Approved**: all shared cases equal row0 immutable descriptor; no race,
   alias, bound, padding, stale-row, nonfinite or dispatch mismatch found.
2. **Minor test gap** (`tests/test_v16.cpp`): GPU coverage tests only
   `HM_SOURCE_2`/`HM_SOURCE_20`, no scale-255 nonfinite/malformed scale, no
   L20 `block_ids`-only selection branch (`sel.blocks` always used, line
   1033-1037), no slot>0/runtime-predicate/dual event test. Add one small
   `HM_SOURCE_8/14`, scale255, and `candidate_ids=null, block_ids` case; my CPU
   harness covers them.
3. **Environment note**: base `test_v16` was host-only; new
   `require_device()` makes ctest `test_v16` fail closed without a HIP device.
   Fine for a GPU test target / gfx dev box; if CPU-only CI runs
   `ctest -R v16` it will now fail (intentional no-silent-skip).
4. **Missed same-row extension**: single-slot decode/spec (`kind=0`, same
   `seqslot`, m up to 513) and compact layers 24..36 still replicate row0 into
   m tmp rows; threading Shared through candidate_ids/compact and proving
   update ordering (rollback writes row0 before next step) is the next win.
   `seq_page_table_tmp` remains needed for multi-run/compact; workspace not
   shrunk.
5. **Maintainability**: add one comment at `forward.cpp:671` stating the two
   invariants (single slot kind1 ⇒ all rows same `seqslot`/table row; row0
   stable until stream completion); current header comment covers API only.
   Test block (~840-1078) is large but self-contained; its CPU oracle duplicates
   GPU shape policy; keep synchronized with `query_tile`.

## 7. Remaining limitations

No device/GPU test run (`test_v16` coverage compiled host-syntax only), no
runtime forward, no timing, no runtime dist/dual GPU run; stream ordering and
graph exclusion are static line evidence; CPU model abstracts WMMA order but
sparse exact fixture matches oracle bits and dense/ties/malformed compare shared
vs replicated bitwise. No private data, network, commits, or writes outside
`work/d114`.
