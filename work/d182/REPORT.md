# D182 REPORT — whole-expert 224-group W2 host planner (Fast8/Dense/D5)

**Verdict:** reusable header-only host planner `w2_planner.hpp` passes all
permanent CPU tests (569 checks × g++, clang++, Clang ASan+UBSan) and four
mutation negative controls. It bridges actual `hml5::Loader` whole-expert
ownership and `fetch` to launch descriptors for the three Q/e224 kernels
without launching anything. No progress is claimed on device parity, real
weights, HIP build, or inference speed. Evidence level L1 source/math + L3
synthetic host CPU.

Reproduce (read-only parent cycle passed by env; nothing else written):
`CYCLE_ROOT=<parent cycle> bash work/d182/run.sh`
Inputs are pinned in `inputs.sha256` (checked inside `run.sh`); deliverables in
`manifest.sha256`. No commit made. Dev CPU only, core 0 lock
(`flock -x <cycle>/limits/0 taskset -c 0`), one job, scratch inside `work/d182`,
`ulimit -c 0 -f 16384`, `TMPDIR` inside work, no actual launches.

## 1. Decision, references, rival, conditions

- **Decision:** adopt/review one compact typed planner (`hm_w2p::Planner`) with
  one whole native expert per resident slot record. It validates the native
  loader's whole-expert ownership on `bind`, loads/seals one expert record on
  `load`, emits typed launch descriptors on `begin` (no launch), tracks
  cancel/complete/fault/recovery, and zeroizes records on release/failure/close.
  No K-shard (`75/75/74` changes output bits; unqualified, rejected), no new
  layout, no arithmetic change, no tolerance, no fallback, no silent model scan.
- **Original/strongest references:** M loader `e09/.../hm_ml5_loader.h/.cpp`
  (`OWN_EXPERT_SPLIT`, `shard_ranks` 171/171/170, `verify_spans` whole-tensor
  span rules, `fetch` header-only/IO failure); Q/e224 `w2.hip`
  (`hm_w2_nm_fast8<224>`: 24×S grid, block 256, shared 2048, masks/act/asc/y/err
  args, error tags 1/2/4/8), `dense.hip` (`hm_w2_dense<224>`: 12×S grid, block
  256, shared 4096, no masks), `d5.hip` (`hm_w2_d5_fast8<224>`: D5-MX 1088B-tile
  layout, 24×S grid, shared 2048, `dense_threshold` 1..33); `d168_mapper.hpp`
  (HMNL v1 streaming pack, deep validation CRC/FNV/padding, scratch failure
  clear); D168 report (layout/loader mismatch, 3-rank split bit mismatch,
  full-G conditional record); D167 (preserve_zero/denormal contract unchanged);
  D142 (native MXFP4/E8M0 semantics, scale 0/255). `d169_bridge.hpp/.hip` are
  ring-contract references only, not compiled.
- **Hypothesis vs rival:** H1: seal record geometry/payload once at load, keep
  only immutable slot metadata + per-slot 128B header CRC (HMNL) + asc validity
  on the hot path; this gives O(S) hot host validation with no O(model) or
  O(record) scan. Rival: re-run deep record validation (D168 FNV over 5.85 MB)
  on every dispatch to catch arbitrary post-seal body mutation. Disproof below
  (§6): deep per-record validation is 6,048× the hot bytes per slot and
  4,500–11,600× the measured host time for S=1, still cannot prevent TOCTOU
  against a mutating device without immutability; our lifetime contract makes
  sealed records immutable while resident/in-flight.
- **Conditions for total improvement** (whole-step factor
  `1/(1-f+f/s+h)` conditional on fixed overlap): the planner can only be a net
  win if (a) records are loaded/sealed once and reused across decode steps so
  the seal cost is amortized, or overlapped with compute/IO; (b) hot host
  validation (`<=1,024*S` B HMNL, `896*S` B D5, `O(S)` state) is smaller than
  the kernel side it supports; (c) the real launch/device differential passes
  and resident record memory fits the target budget. If records are re-packed
  every step, the 47.2 MB (HMNL) / 23.4 MB (D5) logical per-expert load traffic
  and ~11.7 MB extra pack memory dominate; no speed claim is made here. The
  four-part contract (TTFT, decode tok/s, prefill, exact lossless parity) is
  untouched and unmeasured.
- **Next named consumer:** **Coordinator E** — decide whether this typed
  interface and seal-once/hot-header split is the bridge to carry into a real
  HIP launch wrapper/cross-build gate, or reject it; no production change here.

## 2. Compact typed interface (for Coordinator E)

Header `work/d182/w2_planner.hpp`, namespace `hm_w2p`, C++20, no HIP include,
pinned geometry `N=1536, G=224, K=7168, ranks=3, max_experts=512, max_slots=65535`.

```
enum Layout { Hmnl, D5 };
enum Kernel { Fast8, Dense, D5 };          // kernel_info(k): layout, grid_x, block_x, shared, masks, threshold
struct Config { rank, capacity, layout, arena*, arena_bytes };
struct LayerKey { layer, group };          // loader Binding layer/group; kNoId layer = MTP
struct Batch { slots, masks, act, asc, y, err, dense_threshold };
struct Launch { kernel, layout, grid{x,y,z}, block{x,y,z}, shared_bytes,
                N, G, K_live, dense_threshold, has_masks,
                lay, masks, act, asc, y, err, batch_slots, epoch };
struct Status { Code code; u32 detail; u32 kernel_err; };
struct Outcome { Status status; u32 epoch; bool y_ready; };
```

`Planner` methods: `open(Config)`, `bind(loader, LayerKey)`, `load(slot, expert,
loader)`, `zeroize(slot)`, `begin(Kernel, Batch, Launch&)`, `cancel(epoch)`,
`complete(epoch, stream_err) -> Outcome`, `recover()`, `close()`/destructor,
plus const accessors (`owned_count`, `owns`, `slot_state`, `resident_count`,
`record`, `faulted`, `fault`, `in_flight`) and optional deep `verify_slot(slot)`.
`Code`: `Ok, Geometry, Ownership, StaleSpan, CorruptHeader, Scale, Activity,
Result, Kernel, Launch, Slot, Epoch, Cancelled, Recovery, State`.
`cost_model(Layout)` returns exact `CostModel` bytes (below).

Kernel dispatch descriptors emitted by `begin` (typed, no launch):

| Kernel | Layout | grid (x,y,z) | block | shared | args (Q/e224 signatures) |
|---|---|---|---|---:|---|
| Fast8 `hm_w2_nm_fast8<224>` | HMNL v1 | `(24, S, 1)` | `(256,1,1)` | 2048 | lay, masks, act, asc, y, 1536, 224, 7168, err |
| Dense `hm_w2_dense<224>` | HMNL v1 | `(12, S, 1)` | `(256,1,1)` | 4096 | lay, act, asc, y, 1536, 224, 7168, err |
| D5 `hm_w2_d5_fast8<224>` | D5-MX | `(24, S, 1)` | `(256,1,1)` | 2048 | lay, masks, act, asc, y, 1536, 224, 7168, threshold(1..33), err |

`grid.y = S = batch.slots`; active slots are contiguous `0..S-1`, one in-flight
dispatch per planner. HMNL record: `128 + 224*(1536+32*768) = 5,849,216 B`
(header rank = owning rank; N/G/K_live/strides fixed; CRC32 + body FNV64 +
zero padding). D5-MX record: `align128(1536*224*17) = 5,849,088 B`, no header,
in-stream FNV64 stored in slot metadata; `dense_threshold` required 1..33 for D5
and 0 otherwise.

## 3. Loader ownership bridge and fail-closed checks

`bind(loader, LayerKey)` scans loader metadata once (not hot) and requires:
- `spec.expert_latent==1536`, `spec.expert_hidden==7168`, `n_experts in
  1..512`, `census.ranks==3`, `bindings.size()==tensors.size()`.
- For every expert `0..n_experts-1` in the selected layer/group, exactly one
  `OP_EXPERT_W2` and one `OP_EXPERT_W2_SCALE` span, each on the owner rank from
  the same contiguous `base/rem` rule as M `shard_ranks` (512 → 171/171/170;
  rank firsts 0/171/342).
- Binding: `OWN_EXPERT_SPLIT`, `BS_BOUND`, `split_axis==0`, `unit_kind==3`,
  `unit_count==n_experts`, `expert` matches span/tensor, reciprocal `pair`
  binding with matching op/expert/layer/group/own.
- Tensor: `DT_U8`, rank 2, exact `[1536,3584]` / `[1536,224]`, no alias
  (`alias_of==kNoId`), shard matches, `off/abs` exact byte size.
- Span: whole tensor `run_count==1`, `run_stride==0`,
  `run_bytes==total_bytes==off_hi-off_lo`, `file_off==abs_lo`, exact shape/
  lshape/start/stride, `split_axis==0`, no heads, `align==1`, flags exactly
  `SP_SCALE` (scale) or `SP_NONE` (weight) — rejects strided/alias/replicated/
  missing-scale; extent inside shard `data_base..data_base+data_len`.
- Stores span index + full span snapshot per owned expert; missing/duplicate/
  wrong-rank/extra spans fail `Ownership`. Header-only shards bind (metadata is
  valid) but `load` fails closed (`State`, from `fetch` `ST_ERR_IO/STATE`).
- Actual `loader.fetch(span_idx, dst, cap, &got)` reads weight and scale into a
  zeroed staging buffer; partial/error fetch zeroes staging/destination.

`load` re-checks O(1): `census.ranks`, `spans.size()` and exact live span
snapshot for the requested expert → `StaleSpan` if loader was re-sharded/mutated.
Pack/validate:
- HMNL: pinned `hm_d168::ShardMapper(224).map_shard` (whole expert spec
  `rank=owner, start=0, groups=224, k_live=7168`), D168 `map_shard` scratch
  cleared via its documented rejection path, `validate_panel` deep (header CRC,
  magic/version/rank/N/G/K_live, reserved zero, exact length, scale/col padding,
  body FNV64), then scan all 344,064 weight scale bytes rejecting any `255`
  (`Scale`, detail `(g<<16)|row`), copy into slot. `validate_panel`/scale scan
  failure zeroes temp/staging/slot; slot stays Empty.
- D5-MX: direct streaming pack into slot in `d5.hip` tile order (24 tiles ×
  224 groups × 1088 B: 64 scales + 32 j-slices × 32 row-pair bytes), scale 255
  rejected during pack, FNV64 in-stream, native read once + record write once,
  staging zeroed.
- Body/native bytes never enter the hot path. HMNL header CRC covers 128 B;
  body identity is sealed at load. `verify_slot` is a separate deep diagnostic
  (HMNL body FNV + header + scale 255; D5 digest) and is tested, not hot.

`bind` also verifies `LayerKey` selection (main layer `layer=p, group=gi`; MTP
`layer=kNoId, group=gi`), so a 37-layer model binds one layer at a time with
O(layer spans) metadata scan; no model-wide hot check exists.

## 4. Record lifetime, slot counts, status and completion

- **Open:** validates rank<3, layout, capacity `1..65535`, 128B arena
  alignment, checked `capacity*record_bytes <= arena_bytes`; zeroes the whole
  arena; allocates zeroed 5,849,088 B staging; no hidden dynamic record files.
- **Load:** only Empty slot; owned expert only; failure zeroes slot/staging/temp
  and leaves slot Empty. Success marks Ready with expert + sealed digest.
  Duplicate resident experts are allowed (each record is still one whole expert).
- **Begin:** validates planner state/fault/in-flight, layout vs kernel, `S` in
  `1..capacity`, D5 threshold 1..33 (0 otherwise), masks required only for
  Fast8/D5, non-null 4B-aligned act/asc/y/err/masks, err word zero, all buffer
  ranges pairwise non-overlapping (arena full capacity range vs masks S*G*4,
  act S*K*4, asc S*G*4, y S*N*4, err 4; overflow-checked), slots `0..S-1` Ready
  and owned, HMNL 128B header+CRC (failure → `CorruptHeader`, slot Dirty, fault
  latched), asc per slot/group valid (nonzero, `< 0x7f800000`, power-of-two
  mantissa; failure → `Scale`, no state/epoch change), then builds `Launch` and
  marks slots InFlight with a monotonic epoch. No launch performed.
- **Cancel:** only in-flight matching epoch; marks cancelled (idempotent).
  Completion (after drain) returns `Cancelled`, `y_ready=false`, slots Ready
  (kernels never write `lay`; record remains valid), no fault latch. Kernel or
  stream error takes precedence over cancellation.
- **Complete:** checks open/in-flight/epoch (stale/mismatched epoch → `Epoch`,
  state untouched); reads `*err`; stream error → `Launch`; kernel word single
  bits 1/2/4/8 → `Geometry/Activity/Scale/Result`, multi/unknown → `Kernel`
  with `kernel_err`; any fault sets all active slots Dirty, latches fault,
  `y_ready=false`. Success → slots Ready, `y_ready=true`.
- **Recovery failure / recovery:** `recover()` fails `Recovery` while in-flight
  (detail 1) or any slot Dirty/InFlight (detail 2|slot<<8), leaving latch and
  state; after explicit `zeroize()` of all Dirty slots it clears the fault
  latch. `zeroize(slot)` refuses InFlight (`Slot`), secure-zeroes record bytes,
  Ready/Dirty → Empty; `load`/`begin` refuse while faulted. `close()`/destructor
  zeroes the whole arena + staging (+ mapper scratch via D168 failure path).
- **Slot counts:** capacity/resident/Ready/S/user grid.y; tests cover S=0,
  S>capacity, non-contiguous/missing Ready slot, unused trailing slots, OOB
  slot, resident_count, 171/171/170 per-rank ownership on 512-expert metadata
  loader, and MTP layer key.

## 5. Costs (exact, charged separately)

Per expert native payload: weight `1536*3584=5,505,024 B` + scale
`1536*224=344,064 B` = **5,849,088 B** (one expert = one resident record).

| Item | HMNL (Fast8/Dense) | D5 |
|---|---:|---:|
| Record stride | 5,849,216 B | 5,849,088 B |
| Slot arena `capacity*rb` | `S*5,849,216` B | `S*5,849,088` B |
| Staging (planner-owned) | 5,849,088 B | 5,849,088 B |
| Pack scratch | 26,112 B (D168 mapper) | 2,112 B (1,088 block + 1,024 group) |
| Temp record (pinned D168 vector API copy) | 5,849,216 B | 0 |
| Peak pack extra beyond arena | **11,724,416 B** | **5,851,200 B** |
| Peak total for S slots | `S*rb + 11,724,416` B | `S*rb + 5,851,200` B |
| Hot validation bytes/dispatch | `S*(128+896)=1,024*S` B | `S*896` B |
| Hot record-body/native/model scan bytes | 0 | 0 |
| Kernel record-read ceiling/dispatch | `S*5,849,216` B | `S*5,849,088` B |
| Host hot vs record ceiling per slot | 0.01751% | 0.01532% |

- Example sizes: S=1 HMNL peak total 17,573,632 B; S=8 58,518,144 B; S=40
  arena 233,968,640 B (HMNL) / 233,963,520 B (D5) plus pack extras. One
  production layer rank-owned records (171/171/170 experts): HMNL
  1,000,215,936 / 1,000,215,936 / 994,366,720 B; D5 1,000,194,048 /
  1,000,194,048 / 994,344,960 B. All 512 experts one layer: HMNL
  2,994,798,592 B (+65,536 B headers over native), D5 2,994,733,056 B. All 37
  routed layers: HMNL 110,807,547,904 B (+2,424,832 B headers = 18,944 records),
  D5/native 110,805,123,072 B.
- Per-load logical traffic (recurring when loading an expert):
  - HMNL: fetch read 5,849,088; map read 5,849,088 + write temp 5,849,216;
    mapper scratch clear write 26,112; validate read 5,849,216; scale-255 scan
    read 344,064; temp→slot copy read+write 11,698,432; temp zero write
    5,849,216; staging zero write 5,849,088. Total **47,163,520 B** logical
    (reads 23,740,672, writes 23,422,848). The temp copy is the cost of reusing
    the pinned D168 `std::vector` API; no native mirror is allocated.
  - D5: fetch read 5,849,088; pack read 5,849,088 + write slot 5,849,088;
    staging zero write 5,849,088. Total **23,396,352 B** logical (reads
    11,698,176, writes 11,698,176). FNV/scale-255 checks are in-stream.
- No full model scan at bind: bind is O(loader spans) once per layer/rank;
  subsequent load is O(1) span check + per-expert payload; hot begin is O(S)
  state + O(S*128) HMNL header + O(S*G*4) asc, independent of model layers,
  experts and record body bytes.

### Measured host scope (L3, synthetic, single core, no warmup/exclusions)

From `results.txt` (g++ 16.2.1 / clang 23.1.8 / Clang ASan+UBSan; one timed
loop each, no warmup, no excluded iterations):

| Metric | g++ -O3 | clang++ -O3 | clang ASan+UBSan |
|---|---:|---:|---:|
| hot begin+complete S=1 (50k iters) | 917.2 ns/iter, 1,024 B/iter | 394.0 ns/iter | 1,037.5 ns/iter |
| hot begin+complete S=8 (20k iters) | 7,298.4 ns/iter, 8,192 B/iter | 3,202.8 ns/iter | 7,992.2 ns/iter |
| deep `verify_slot` S=1 (16 calls) | 4,641,689.9 ns/call, 6,193,280 B | 4,571,314.2 ns/call | 4,676,493.3 ns/call |
| deep/hot bytes (S=1) | 6,048.1× | 6,048.1× | 6,048.1× |
| deep/hot ns (S=1) | 5,060.6× | 11,603.0× | 4,507.6× |
| VmHWM (max RSS) | 73,208 KiB | 73,316 KiB | 84,316 KiB |
| synthetic payload scratch | 17,547,264 B (<64 MiB) | same | same |

These are host planner validation costs only (not device/kernel speed, not
TTFT/decode/prefill/task speed). `run.sh` total wall time ~24 s on core 0
including three builds/tests and four mutant rebuilds.

## 6. Fault tests, negative controls, disproof, explicit limits

Permanent CPU fault tests (`test_d182.cpp`, 569 checks) cover every requested
case; all run after the final edit via `run.sh`:

- **Corrupt header:** HMNL magic/rank/dims/stride/reserved/CRC mutation at
  dispatch → `CorruptHeader`, slot Dirty, fault latched, dispatch blocked,
  `recover` fails while dirty, zeroize+recover succeeds, reload valid. Also
  seal-time header/padding/FNV validation via D168 `validate_panel` (sealed
  path) and `verify_slot` body-FNV tamper detection (detail 40).
- **Stale span:** mutate live loader span `file_off`, span vector size/count,
  `census.ranks`, or span flags after bind → `StaleSpan`; restore succeeds.
  Also header-only loader binds metadata but load fails closed (`State`).
- **Invalid scale:** native weight scale byte 255 at first and last `(g,row)` in
  HMNL and D5 payload rejected at seal (`Scale`, detail `(g<<16)|row`, slot left
  Empty/zeroed); invalid activation scale bits (`+0,-0,-1,1.5,NaN,+Inf,
  non-pow2 subnormal, max finite`) rejected at begin (`Scale`, no epoch/state
  change); valid power-of-two asc boundary values accepted; kernel status bit 4
  mapped to `Scale` with fault/dirty/recovery; all other kernel single/combined
  bits (1,2,8,6,12,16) and stream error mapped exact.
- **Cancellation:** cancel wrong epoch / idle rejected; cancel in-flight
  (idempotent), drain returns `Cancelled`, `y_ready=false`, slots Ready,
  planner healthy; cancel then kerr → error precedence; cancel then stream error
  → `Launch`; cancel/drain/recover flow.
- **Recovery failure:** `recover()` while in-flight fails `Recovery` (flight
  preserved); with Dirty slot fails; with one of two Dirty slots still fails
  after zeroizing only one; zeroize InFlight refused (`Slot`); after zeroizing
  all dirty slots `recover()` clears latch and new load/dispatch succeeds;
  load/begin blocked while faulted.
- **Geometry/fail-closed:** bad rank/capacity/layout/null/misaligned/short
  arena; wrong spec dims/n_experts; 25+ loader binding/tensor/span contract
  mutations at bind; layer/group key mismatch; owner mismatch; duplicate/
  missing/non-W2 span; alias/strided/replicated/missing-scale flags; extent past
  shard; non-owned expert load; S=0/S>capacity/non-contiguous slot; null/
  misaligned/overlapping buffers (all pairs incl. arena/err/masks/act/y);
  nonzero err_flag; Dense threshold !=0; D5 threshold 0/34; wrong kernel/layout.
- **Record lifetime/zeroization:** open zeroes dirty arena; slot zeroize
  (Ready and Dirty) zeroes bytes; corrupt-slot zeroize; close and destructor
  zero full arena; failed load zeroes destination; tests observe zero bytes
  through raw memory pointers after release (mutation control confirms).
- **Layout/arithmetic checks:** D5 record compared byte-for-byte against an
  independent test-side oracle built from generated native bytes (5,849,088 B);
  HMNL record validated by pinned D168 deep validator + header field checks;
  cost model constants checked against D168 geometry.
- **Negative controls (`run.sh`):** `header_magic_off` fails on corrupt magic
  marker; `scale255_scan_off` fails on `invalid scale 255 accepted (HMNL)`;
  `zeroize_noop` fails on `zeroization failed (corrupt slot)`; `stale_span_off`
  fails on `stale span accepted (file_off)`. Each mutant rebuilds/runs and must
  fail with the named marker.

**Disproof / negative result (body tamper boundary):** after seal, flipping a
HMNL body nibble byte is accepted by hot `begin`/`complete` (no record-body
scan; test proves it) and is caught only by deep `verify_slot` (FNV) or a real
device status tag; for D5, flipping a sealed record byte behaves the same and
is caught by `verify_slot` digest. Deep per-record validation on every dispatch
would read 6,193,280 B and cost ~4.6 ms per record here versus 1,024 B and
~0.9 µs hot (measured ratio 6,048× bytes / 4,500–11,600× time for S=1). This is
the deliberate seal-once tradeoff; callers must keep sealed records immutable
until zeroized, and must not mutate exported `record()` memory.

**Explicit limits / unverified:** no real launches, no HIP compile or gfx1151
device differential, no real weights/checkpoint, no inference speed measurement,
no production enablement. The loader fixture builds actual `hml5::Loader` public
state matching `shard_ranks` rules and exercises real `Loader::fetch` over
generated synthetic files (not `parse_all`/`shard_ranks` themselves; no real
safetensors checkpoint supplied). Header rank is owner rank for whole-expert
records (kernels ignore the HMNL header; host enforces it). Pinned D168
`ShardMapper` has a private scratch buffer; planner clears it through the
mapper's documented rejection path (`null_native` clears scratch) after each
load/close — no weight bytes retained by policy, but that relies on D168's
implemented rejection behavior. HMNL load pays one temp-record copy because
D168's API takes `std::vector`; counted above. No full model-layer loop is
implemented: one planner instance binds one rank + one layer/group; caller
creates/reuses per layer and decides residency/slot counts.

## 7. Reproduction and files

`CYCLE_ROOT=<read-only parent cycle> bash work/d182/run.sh`
(uses core 0 / `limits/0`; override `CORE`/`LOCK` if assigned differently).

Files in `work/d182`: `PLAN.md`, `REPORT.md`, `w2_planner.hpp` (reusable
header), `test_d182.cpp` (permanent CPU fault tests + independent D5 oracle +
benches), `run.sh` (checksum verification, g++/clang++/ASan+UBSan builds,
mutation controls, cleanup), `inputs.sha256`, `results.txt`, `manifest.sha256`.
No input file or checkout source was modified; no binaries/scratch retained.
