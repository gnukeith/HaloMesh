# D42 schedule / LH-DEC38: widen dedup scheduling to M=65..96

Status: dev-only source investigation, prototype patch, CPU host contract tests,
[Local workflow details omitted.]
SSH, cluster, GPU, HIP compilation, deployment, cargo, tracked edits, or commits.
No device parity, VGPR, LDS occupancy, or speed is claimed from CPU results.

## Bottom line

1. **Hypothesis verified in source, with a precision.** Above M=64 the runtime
   dispatch changes from dedup to grouped: `forward.cpp` selects grouped when
   `slice.original >= e.grouped_min`, and the default `grouped_min` is 65. At
   M=65..96 grouped selects routed height 16 (`expert_rows(65..96,384)=16`) and
   shared height 64. The dedup API rejected M>64 (`hm_moe_decode_dedup_scratch_bytes`
   returned 0), and the old `launch_dedup` fallback for non-native M>32 was
   `run<3,64,64>` with `Schedule<64>`. There is no hidden M=64-only cliff in the
   schedule code itself; the change is the runtime dedup/grouped threshold plus
   the missing 96-row specialization.
2. **Feasible, implemented as a separate 65..96 specialization, <=64 unchanged.**
   `DecodeSchedule<96>` fits `order[96]`, `active[768]`, and `ExpertJobs<96>`
   `jobs[96]`. New `Limit=96` paths append slabs 64 and 80 to the existing
   `0,16,32,48` sequence and preserve per-row accumulation and lane-tree order for
   all rows common with the old path. Dispatch for M=65..96 uses `M=3, Size=96,
   Limit=96` (`Short=3`, so the 64-bit `job_mask` path is not used), or native
   `M=16, Size=96, Limit=96`.
3. **Important negative evidence.** Grouped and dedup are different arithmetic
   kernels (WMMA tiles vs dot2/group-product reductions). Moving M=65..96 from
   grouped to dedup cannot preserve bitwise equality with the current M=65..96
   grouped outputs. Within the dedup family, common rows preserve order; across
   the dispatch boundary, baseline parity is intentionally changed and remains
   an unverified device gate. If exact baseline bit equality at M=65..96 is
   mandatory, this dispatch change is non-equivalent by construction.
4. **Source reachability at S=8 is config-dependent.** Legal S=8 plans with M=64,
   65, 72, and 96 exist. Suffix/external-seed drafting reaches all four in v8 and
   v3; default adaptive learned drafting at active=8 (`spec_max_active=3`,
   no suffix hit) has `draft_cap=0` and only reaches M=8. Learned drafting reaches
   64/65/72 in v8 only with `HALOMESH_SPEC_MAX_ACTIVE>=8` and
   `HALOMESH_SPEC_MULTI_K` high (per-slot max 8 drafts, 9 rows, so S=8 max 72).
   v3 has no DSpine2 (`kMtpBlock=5`), so learned S=8 rows cap at 48. M=96 at S=8
   requires suffix/external seeds (per-slot cap 16 drafts, 17 rows; budget 568).

## Exact paths verified in read-only source

Read-only bases were `cand-c-v7b-cross/src` and `spellbreak-c-v2-cross/src`,
then the supplied v8 and Spellbreak v3 delta patches were applied in private
/tmp copies only. Line numbers below are from staged v8; v3 has the same
dedup/linear lines and shifted runtime lines noted where useful.

| M | Default path in v8/v3 before this patch | Dedup state | Grouped dispatch |
|---|---|---|---|
| 64 | `slice.original=64 < grouped_min=65`: dedup, one chunk 64 | `run<3,64,64>`, `Size=64`, `Limit=64`, `Schedule<64>`, 512-thread schedule; scratch 6,150,416 B for K5120/H768/E384/top6 | not used |
| 65 | `65 >= 65`: grouped | direct dedup API returns 0 (`m > 64`); if grouped_min raised: chunks 64 + persistent 1 | routed `expert_rows(65,384)=16`, shared 64 |
| 72 | `72 >= 65`: grouped | direct API returns 0; grouped_min raised: chunks 64 + 8 (`run<1,16,8>` path) | routed 16, shared 64 |
| 96 | `96 >= 65`: grouped | direct API returns 0; grouped_min raised: chunks 64 + 32 (`run<3,64,32>` path) | routed 16, shared 64 |

Key source locations:

- `kernels/hip/grouped.hpp:20,63-71,109-123`: `ExpertJobs`, `DecodeSchedule`,
  old `schedule_bytes`, `expert_rows`, `tile_capacity`.
- `kernels/hip/linear.hip:2183,2252,2299,2387,2398-2407,2409-2504`: old
  `dedup_long<..., DecodeScratch<64>, ExpertJobs<64>>`, `dedup_shared_long`,
  `dedup_project`, `dedup_reduce`, scratch validation `m > 64`, and
  `launch_dedup` dispatch. Old M>32 non-native fallback at line 2494 is
  `run<3,64,64>`; native fallback at line 2502 is `run<16,64>`. Schedule
  threads at line 2429 are `Size == 16 ? 256 : 512`.
- `kernels/runtime/src/forward.cpp`: v8 lines 1530 (`slice.original >= grouped_min`)
  and 1578 (`slice.tile(r0,kDedupChunkRows)`); v3 lines 1510 and 1558.
- `kernels/runtime/src/runtime_internal.hpp`: v8 lines 237 (`kDedupChunkRows=64`),
  1521 (`grouped_min=65`), 1553 (`kMrFfnMaxRows == kDedupChunkRows`);
  v3 lines 204, 1403, 1435. Default/env: `engine.cpp:1171` parses
  `HALOMESH_MOE_GROUPED_MIN_M` in 17..4096.
- Multi-run FFN graphs remain excluded for rows >=65: `multirun_ffn_graph.hpp:20-21`
  (`kMrFfnGroupedMin=65`, `kMrFfnMaxRows=64`), :190 and :199.
- Direct old-fallback failure witness if scratch `m>64` were bypassed: old
  `Size=64` has `order[64]` and `ExpertJobs<64>::jobs[64]` for 96 rows, and
  `ids[8*64=512]` for up to 96*6=576 routed slots; `schedule_bytes(96)` old
  would be 135,440 B instead of 301,456 B. M=96 native/non-native needs 1024
  schedule threads to load all slots.

### S=8 reachability evidence

- `engine.cpp:1568` (`valid_spec_batch`) rejects n<2, rows>576, images, duplicate
  sequence slots, and per-slot token_count>513; pure decode needs at least one
  decode and rows equal sum of slot token_counts. Legal S=8 witnesses:
  M=64 `[8,8,8,8,8,8,8,8]`; M=65 `[9,8,8,8,8,8,8,8]`; M=72 `[9 x 8]`;
  M=96 `[12 x 8]` (each drafts = token_count-1).
- Suffix/external path (v8 and v3): control-plane `seed_drafts_for` at
  `control-plane/src/ffi.rs:3384-3411` uses `scheduler.rs:39` default suffix
  max 128 (`scheduler.rs:923` sets SpecConfig max_spec), with
  `concurrent_suffix_limit` (`ffi.rs:2262`): at active>=2 narrow, match 6..9
  gives 8, match >=10 gives 32, template gives 32. `hm_engine_seed_drafts`
  (`engine.cpp:2836`) accepts up to `kSpecMaxDrafts`; `step_plan_build`
  (`engine.cpp:1770`) calls `apply_external_seed` (`spec.cpp:1078`), which sets
  `suffix_hit=true`, `pending_draft_count=min(suffix_limit, seed size)`,
  `offer={}`. `batch_draft_counts` (`engine.cpp:1688`) then uses `draft_cap`;
  at active=8 and suffix_hit, `runtime_internal.hpp:657` returns 16 drafts
  when not backed off. `allocate_drafts` budget is 576-8=568, so up to 16
  drafts per slot (17 rows) are valid. External seeds set `meta.draft_source`
  nonzero (`engine.cpp:1694`), so `sm.deferred` is false and the plan parser
  deferred cap of `kMaxDraftBlock+1=9` (`engine.cpp:1638`) does not apply;
  `valid_spec_batch` admits token_count 12/17.
- Learned path: v8 has `kMaxDraftBlock=8` and DSpine2 (`kDspine2Block=8`) at
  `runtime_internal.hpp:102,71,657-666`; default `spec_max_active=3` and
   `spec_multi_k=2` (`runtime_internal.hpp:1520`, env `engine.cpp:1174-1175`).
  At active=8 above max_active and no suffix_hit, `draft_cap` returns 0, so
  default learned drafting gives M=8. With `HALOMESH_SPEC_MAX_ACTIVE>=8` and
  `HALOMESH_SPEC_MULTI_K=8`, per-slot draft limit is <=8, token_count<=9, and
  budget 568 admits M=64/65/72; M=96 is not reachable by learned drafting at S=8.
  v3 has `kMtpBlock=5` (`v3 runtime_internal.hpp:69`) and no DSpine2, so
  learned per-slot token_count<=6 and S=8 max is 48; M=64+ at S=8 in v3 relies
  on suffix/external seeds. REJ-K68's M=56..72 observation is consistent with
  T1 DSpine2 multi-k=6/8 plus `SPEC_MAX_ACTIVE=8`.

### Bitwise arithmetic order

- Dedup order for a row/expert: `group_product` accumulates 16 FP16 pairs into
  `part[j%4]` (`linear.hip:95-108` in v8 base), returns
  `((part0+part1)+(part2+part3)) * a.scale * w.scale`; `shared_dot` decodes the
  weight group once and accumulates `total[r] += group_product(...)` per row;
  W13 runs q=0 (W1) then q=1 (W3) into separate sums and finishes with
  `finish_hidden` (BF16 rounding boundaries); W2 stores BF16 partials and
  `dedup_reduce` sums topk partials in `order` from `expert_order` (ascending
  expert ID) then adds shared last.
- Lane tree: 32 lanes use XOR-style tree order 16,8,4,2,1; W2 uses 8 lanes
  with 4,2,1. Per-lane group order is ascending group index in steps of lanes.
- `Limit=96` adds only slabs 64 and 80 after the old `0,16,32,48` slabs. For
  rows common with Limit=64, every `sums[r]` receives the same group sequence
  and same tree; extra slabs early-return when `base >= Full && base >= rows`.
  `Full` (routed 16, shared 32), `rows=16`, cache capacity (`First?32:16` for
  Limit 64/96), `dedup_rows` paths, and `M=3`/`Short=3` dispatch are preserved.
  Native Size=96 uses `dedup_project` limit 96 and `dedup_bf16<16,...,96>` with
  unchanged 16-row BF16 reduction order.
- Capacity/masks: `DecodeSchedule<96>` has `active[768]` and `order[96]`;
  `ExpertJobs<96>` has `jobs[96]`; schedule id array is `ids[8*96=768]`;
  Size=96 schedule block uses 1024 threads, enough for max 96*8=768 slots.
  `job_mask` remains 64-bit and is only used when `Short<3`; the existing
  `static_assert(Rows==16 && Split)` inside that branch still rejects Size=96
  mask dispatch. New M=65..96 non-native uses M=3/Short=3 (no mask), and native
  uses M=16 (no mask).
- **Not equivalent across kernels:** current M=65..96 grouped uses WMMA tiles
  (routed BM16, shared BM64) and cannot match dedup dot2 arithmetic bits. The
  host check validates dedup-internal order equivalence for common rows and an
  independent reference order for extended rows; it cannot and does not assert
  cross-kernel parity or device FP16/dot2 rounding equality.

## Patch and v8/v3 applicability

Deliverable patch: `d42_schedule_delta_vs_cand_c_v8.patch` (SHA256
`00ff0a7ab600f2d181bad0509aebb7601907d1e4e69d1c231b72df855c29f87d`, 216 lines).
It applies cleanly with `git apply -C3 --whitespace=error` forward and reverse
to both staged v8 and staged v3 (v3 has offset line numbers in forward/runtime
files; hunks do not cross the TopK-only differences in linear.hip). Changed
files in both stages (6):
1. `kernels/hip/grouped.hpp`: `schedule_bytes` adds `DecodeSchedule<96>` for
   m>64, preserves 16/64 thresholds.
2. `kernels/hip/linear.hip`: template `Size` on `dedup_long`, Limit=96 slabs
   64/80, Size=96/Limit=96 static assert and capacity/full rules, native
   `dedup_project` limit 96, scratch limit 96, Size=96 schedule threads 1024,
   non-native M=65..96 `run<3,96,96>`, native M=65..96 `run<16,96,96>`.
   <=64 dispatch lines remain `run<4>`, `<1,16,8>`, `<8>`, `<3,16,16>`,
   `<3,64,32>`, `<3,64,64>`, `<16,64>`.
3. `kernels/runtime/src/runtime_internal.hpp`: `kDedupWideRows=96` next to
   `kDedupChunkRows=64`; static asserts; `grouped_min=65` unchanged;
   `kMrFfnMaxRows==kDedupChunkRows` unchanged.
4. `kernels/runtime/src/forward.cpp`: `wide_dedup` for spec-verify spans with
   `!n_image_rows`, `slice.offset==0`, `slice.original` in 65..96; only these
   spans bypass grouped and use tile width 96. Plain prefill/decode, images,
   nonzero offsets, and non-spec spans keep old dispatch and 64-row chunking.
5. `kernels/runtime/src/workspace.cpp`: target dedup scratch sized for 96 rows;
   draft scratch stays 64. Raw target scratch grows 6,150,416 -> 9,323,920 B
   (+3,173,504 B/lane; padded dual-arena change +6,346,752 B).
6. `kernels/tests/test_v10.cpp`: accepts 65/96 scratch, rejects 97; no existing
   <=64 public scratch contract changed.

Static LDS note (not compiled): `dedup_shared_long` First=true Limit=96 uses
`tile[96][32]` 12,288 B plus `cache[17*32]` 36,992 B = 49,280 B static vs
45,184 B at Limit=64; native `dedup_project` similar. `float sums[96]` and
1024-thread schedule blocks may affect registers/occupancy. No VGPR/spill or
occupancy claim is made.

## Host tests and reproducible check

`verify.sh` pins read-only input hashes, stages v8/v3 in a private mktemp
directory, checks patch forward/reverse application and changed-file set,
checks source contract text, builds/runs `d42_schedule_host.cpp` against both
patched stage `grouped.hpp`/include trees with core13, ulimit -c 0, no parallel
build:

```
bash work/d42-schedule/verify.sh \
  <research128>/cand-c-v7b-cross/src \
  <research128>/spellbreak-c-v2-cross/src \
  <cand-c-v8>/cand_c_v8_delta_vs_cand_c_v7b.patch \
  <spellbreak-c-v3>/spellbreak_c_v3_delta_vs_v2.patch
```

Observed result (`observed.txt`, final run): **checks=528619 failures=0** on
v8 and v3 for:
- GCC 16.2.1 `-std=c++20 -O2 -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off`
  both stages; runtime RSS 6,360 KiB (v8) and 6,216 KiB (v3), under 240 MiB.
- Clang 23.1.8 `-O1` and `-O2` `-fsanitize=address,undefined -fno-sanitize-recover=all`
  both stages; RSS 48,084-51,332 KiB, zero sanitizer diagnostics.
- Mutation checks all caught: `schedule_bytes(65..96)-><64>`; Limit=96 slab
  64/80 dropped; spec-verify wide dispatch disabled; `m<=64` scratch rejection
  restored; source contract `m>96` changed to `m>64`.

Host test coverage (models launch/arithmetic host-visibly, includes actual
  patched `grouped.hpp` schedule helpers/types):
- schedule layout, `DecodeSchedule<16/64/96>` sizes (9,296 / 135,440 / 301,456
  B), `schedule_bytes` thresholds; full `ExpertJobs<96>`/`active[768]`
  boundary; M 16..96, topk 1/3/6/8, experts topk..512, full/empty/uneven
  lists, thresholds 4/8/16/64; mask width and Short=3 protection; invalid
  duplicate/out-of-range `expert_order`.
- scratch bytes exact values at M64/M96/draft64, monotonic range, strict m/topk/
  experts/k/h validation, alignment/scratch-size rejection, launch plan table
  for M=64,65,72,96 non-native/native nt and non-nt, fused/route logits caps,
  schedule thread >= slot capacity, old Size64 failure witness, workspace delta.
- runtime dispatch/chunk model for M=64/65/72/96, spec verify true/false,
  images, offset, grouped_min 65/17/97; unchanged <=64 and non-spec paths.
- arithmetic order: Limit64 vs Limit96 bit equality on common rows, independent
  lane-tree/group-order reference for rows up to96, dedup_rows capacity variants
  (16/32/64/192, lanes 8/32), W1/W3/W2, finish/store/reduce order (ascending
  expert order then shared last), zero/subnormal scales (`scale(0)=0x00400000`),
  poison NaN inactive rows/caches, uneven/nonaligned block counts and rows
  (1,2,3,5,17,33,65,193; M 1..96), error-code first-reject semantics.

## Future benchmark source

`d42_schedule_bench.hip` is standalone public-API AB/BA source for a future dev
machine build; **not compiled or launched here** (HIP build/device prohibited).
It uses M in {64,65,72,96}, K=5120, H=768, E=384, topk=6, balanced/skewed routing,
a 20-expert U2 arena (~114.3 MiB) plus raw FP8 shared weights (~11.8 MiB),
poisons outputs, checks finite and same-arm repeat bit equality (explicitly does
not claim cross-arm parity), uses ABBA event timing with a 32 MiB flush kernel,
and rejects unknown/invalid CLI/options. Plan at default `--flush-mb 32`:
177,532,100 B = 169.31 MiB, below 240 MiB; actual allocations are checked
against the cap before and after `hipMalloc`. Arm A is grouped BM16/BM64
baseline, arm B is widened dedup96. Build/run syntax remains unverified until a
future dev cross-build.

## Exact hashes

Read-only input files (SHA256):
- v7b `grouped.hpp` `61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25`;
  `linear.hip` `16a0af62a71f630b67469fcd10e3b31f8e6cf17abe747ba5db5bbc0e14baef59`;
  `runtime_internal.hpp` `88416b0a482cfdad7eb248eaa686157ce4248f3cb74e1bca85688413375b2e87`;
  `forward.cpp` `7b773c1d7311b7cd4238cd2fb42ae16328249ba3139fe8f2e25509968cef5259`;
  `workspace.cpp` `893c5c605646301117e6b9c3f1c6370e3b05fd5407010db1bb1e3b5c68497c2d`;
  `test_v10.cpp` `c339c0a542472f716d251b52788669f2ee36d1c0a3ea060e3cbaac9d1ca8124d`.
- v2 `grouped.hpp` `61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25`;
  `linear.hip` `7c391655f1042e430cbcb7c40be446d3a098d0a16dfff47cbb7c53f9ada0b1b5`;
  `runtime_internal.hpp` `e2e398ca92cba3e3ad414d114a595536759fc8dc7a083b6f2e488f057c03f7a0`;
  `forward.cpp` `4b6fa34699cf8bfe20f90b881496b1979e77b48d5b771d462c043bc2d8f4b8d7`;
  `workspace.cpp` `216f21ebe952c79cf2e0ecb59df9e58124a6049d850282636c704f95026b5dc1`;
  `test_v10.cpp` `c339c0a542472f716d251b52788669f2ee36d1c0a3ea060e3cbaac9d1ca8124d`.
- v8 delta `dba5006b7fbe9db67152501baf246c142d74ac5b7f9947cecfeaab845eecb32b`;
  v3 delta `830432a293adb7a47942fa8c393641eee1d1f08f5f7b015f177d2a139fac67dc`.
- staged base v8: `grouped.hpp` current hash above; `linear.hip`
  `d9f3d8da85752611da77bfbe4f81159935b48e4a86efbba917f945b79ab0df8a`;
  `runtime_internal.hpp` `aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c`;
  `forward.cpp` `49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718`;
  `workspace.cpp` `1b8cbb2e84d23e250fb5dc643b5ba3cde90ba335b58b263058cbe5e816ae1119`.
- staged base v3: `linear.hip`
  `8004c7ac7e9590ce5ad2270ba847c56cc1fd4c05ba41adf76dba4f1d1c8b6150`;
  `runtime_internal.hpp` `fc7bddf26931433d968ef61f78043659660db00dba026496a5b48a953f51a3f9`;
  `forward.cpp` `d44b8918bb14420c3f28c9693ef0e7cfe3c8e2973693b2c702dddeb72183386a`;
  `workspace.cpp` `216f21ebe952c79cf2e0ecb59df9e58124a6049d850282636c704f95026b5dc1`.
- patched v8: `grouped.hpp` `52a8ac104699035c1bc651d93d6f2b21463abd918aea40773ca7b1f88aac3bfc`;
  `linear.hip` `45183cd5414f8e092503f8fbb893ad2ba523ea46e3feb54e7fc4df41f2d68482`;
  `runtime_internal.hpp` `4792746e3c3f36e29a668174ecb235af5f0c349e8af5871eef635b2520b5431e`;
  `forward.cpp` `f40146b66d89a58b43c3ffd8a15aa34a07c5318353880eaad2af9bd59ccb00c3`;
  `workspace.cpp` `3da48cf0a8f042b5531e24a6bf087f63ccba0d6903c859cd15b06403941ddb80`;
  `test_v10.cpp` `d7b26acbec9b60f1c980e56250e0834658bd4eaf35e94f9a697364c977387297`.
- patched v3: `grouped.hpp` `52a8ac104699035c1bc651d93d6f2b21463abd918aea40773ca7b1f88aac3bfc`;
  `linear.hip` `adead208365ea2b23735e516b7ca1681d1589d2e0f903b2af88d007aeafcd088`;
  `runtime_internal.hpp` `b1e142f8d667b1b74917a9022786d55184d1f6913d892f7610dd6e593a73d801`;
  `forward.cpp` `3e32aec61ecc3aebd489e2de70809982d917a615ad347c71d07cd9a9b4bb6a60`;
  `workspace.cpp` `0679282abcb516e07377a1b924b7b1809f19864e178678b82e97e3bf26403937`;
  `test_v10.cpp` `d7b26acbec9b60f1c980e56250e0834658bd4eaf35e94f9a697364c977387297`.

Deliverables (current):
- `d42_schedule_delta_vs_cand_c_v8.patch`: `00ff0a7ab600f2d181bad0509aebb7601907d1e4e69d1c231b72df855c29f87d`
- `d42_schedule_host.cpp`: `87ab718047507d9ee8282edfcbf01cc9341442604aa56e84107647fced4fe552`
- `verify.sh`: `4dda36944fcdd4cc98da5ce5b7dc88ada747f758ade78ebf950bcc962a99fd22`
- `d42_schedule_bench.hip`: `692e013df8b6029bca9786dc08a6189de1807b7a13736ae1c0ef361a76a1b996`
- `observed.txt`: `0e76f1b5e30423cd97304103a61301c4535d49137bdf6780aa943451650faed4`
- `REPORT.md`: see `SHA256SUMS` (manifest excludes itself).

## Limitations and negative evidence (not verified here)

- No HIP compile or GPU execution. `linear.hip`, runtime, and test_v10 changes
  have not been compiled on device. `float sums[96]`, 1024-thread schedule
  blocks, raised LDS, and `dedup_long` unrolling may change VGPR/spill/occupancy
  or fail resource limits; no VGPR, spill, LDS occupancy, or speed claim.
- Host arithmetic model uses host float operations with volatile ordering and
  actual patched `formats.hpp` BF16/SiLU helpers plus actual `grouped.hpp`
  schedule helpers. It does not model gfx1151 FP4/FP8 decode, `fdot2` rounding,
  scheduler barriers, or GPU memory behavior; no device parity is claimed.
- Dispatch change is scoped to `e.plan.spec_verify`, no image rows, offset 0,
  original 65..96; it overrides `grouped_min` in that range. Prefill tails and
  non-spec decode at 65..96 stay grouped. Multi-run FFN graph eligibility still
  excludes rows>=65 (`kMrFfnGroupedMin=65`, `kMrFfnMaxRows=64`), so this does not
  make M=65..72 eligible for A22b graphs.
- Plain prefill and non-spec decode at M=65..96 still take grouped BM16; a full
  prefill tail in 65..96 is not covered by this dispatch override. If that is
  desired, it needs separate parity and memory review.
- Workspace target scratch grows from 6,150,416 to 9,323,920 B per lane
  (+3,173,504 B; padded dual region +6,346,752 B). Runtime workspace layout and
  its `private_lane` cap were not compiled/run here; confirm private-lane and
  device memory headroom on the dev build before silicon.
- Cross-kernel grouped vs dedup bit equality is not preserved and cannot be
  claimed. Greedy/sampled parity across the dispatch change and against the
  baseline must be measured on device before any merge or deployment.
- `d42_schedule_bench.hip` is uncompiled source; its ABI size estimates and
  public API calls are for a later dev cross-build. Default memory plan
  177,532,100 B (169.31 MiB) is below 240 MiB by calculation, but device
  allocation is rechecked only when the future benchmark is built/run.
- Existing HIP kernel tests (`test_v10.cpp` etc.) were not built/run; only the
  host contract and source checks ran. No cluster, deployment, global, tracked,
  or commit changes were made. /tmp scratch and generated build artifacts were
  kept outside the checkout and removed; no core dumps were created.
