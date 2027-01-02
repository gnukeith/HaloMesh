# D218 | C | 2026-12-30 | rolling 191-row bank for unselected batch

**Deliver:** `roll191.patch` (3 files, applies `-p1` on C19 candidate) +
`d218.cpp` host double/oracle + `run.sh`. All controls PASS in
`results.txt`. This is L3 host + L1 exact C19-dispatch counts, not GPU timing.

## Delta

* `runtime_internal.hpp`: `kRollKvRows = kWindow + kAttnLongRowBatch - 1` (191),
  `roll_kv_slots(batch)=191+rows*max_picks`, two defaulted bools on
  `attention_kv_build_batch`.
* `runtime_ops.hip` `k_attn_kv_build_batch`: rolling bank only.
  * window row absolute `p=window_start+off` writes `kv[p%191]`;
    first chunk (`roll_first`) writes all `span` rows with `ceil(span/rows)`
    window blocks; later chunks write only `rows` new rows with 1 window block
    (`off=span-rows..span-1`).
  * window index per ordered col `0..row.windows-1`:
    `v=((window_start+row.window)%191+col)` minus 191 once if `>=191`;
    padding/pick layout unchanged except pick slot base `191` instead of `span`.
    Row order is still ascending absolute window then top-k `t` order.
  * pick branch slot = `191 + bi*max_picks + t`; zero/idx -1, `group<0`,
    page-miss and scale-reject paths byte-for-byte unchanged.
  * packed `window_tmp`/ring remains sole authority; no capture/journal change.
* `forward.cpp` unselected per-batch loop passes `roll=!selected`,
  `roll_first=(off==0)`, and `pa.n=roll_kv_slots(batch)` (first chunk full,
  next chunks 1 window block; launches/barriers unchanged). Selected branch,
  shared branch, `m1` and C19 `SplitKvRun` are untouched; split keeps its
  1-build whole-window plus staged remap. No cross-request state: every
  first chunk rewrites its complete active span, every later chunk only its
  new rows, picks always rewritten at `191+bi*max_picks`; max slots
  `191+64*512=32959 =` old saturated `span(191)+picks`, same 32.2 MiB slice
  of existing `tmp_bf16` (40 MiB max window+picks already bounded by 64 MiB).

Patched hashes: `runtime/src/forward.cpp` `a38752d8…`,
`runtime_ops.hip` `34e8e682…`, `runtime_internal.hpp` `115b9ccd…` (full in
`patched.sha256`). C19 manifest hash
`e9826a8b6b086f2ebf6f71f2225dba9fe20740a755c9a25d40056f6934004d55`, checked
by `sha256sum -c --quiet manifest.sha256` + `inputs.sha256`.

## Source-derived tests (all in `results.txt`)

Host double copies `LongKvBatch`, both unpack functions, epilogue/scale math,
C19 `split_kv_plan`/`split_kv_index`, grid/thread-owned writes, raw BF16
extract plus deterministic scalar MLA-probe output; oracle decodes packed rows
per absolute position and latents via page table. Each row compares raw
`uint16_t` ordered keys + output words (memcmp), range `[-1,n)`, and rolling
slot identity (no foreign read).

* Codec: 65,536 FP8×E8M0 pairs (64,210 finite), all 65,536 raw BF16 words
  through wrap maps, +/-zero `0x0000/0x8000`, scale0 finite, scale255 and
  FP8 mag127 reject.
* Original vs roll191 vs bad190: first tile span191 (`p2048,c64`), 2/5-tile
  wrap, p127/128/129 c129 (cr0 64-row; also window_start growth), growth
  p900 c200, partial 97/113/49 and tails 1..65 incl 32/33/48/63, cr0/1/2,
  page boundaries with missing pages, signed zero, all-bf16, selected route
  and late 330k unselected cr1/cr2. 5 data faults (halo s255, later-row s255,
  later FP8 NaN, latent scale0, latent FP8 NaN) reject both; valid runs
  accept. 190/same is only when first span≤190 or chunks≤32 (no ≥190 span:
  partial_c49/c63/tails≤48/33); 190 fails first_tile191/wrap/127-129/97/113/
  growth/cr*/page/signed/allbf16/64-65 exactly where `span>190` or a 64-row
  chunk wraps. `no foreign`=1 every rolling case.
* C19 dispatch gates: base p330k,c1024 splits (166,663 rows vs 527,344);
  prefill=0, selected=1, distributed=1, unaligned, cr1, tiny-gain all flip
  off; selected p400k,c200 is SEL; split vs orig vs roll keys/output equal.
* C19 split `win_span=1151,dense=162849,overflow=2663`, split rows vs batch
  rows `166,663/527,344`; split keys/output exact vs batch/rolling.

## Counts after C19 dispatch (`N=409600` cold solo, per rank)

`win_rows` = window unpacks (first tile included); blocks = window-row kernel
blocks (picks blocks unchanged, not counted); kills = launches.

| arm (block/dual,lane) | C19 win_rows → NEW | C19 win_blocks → NEW | unsel chunks/runs | unsel rows old→new | saved logical B (528r+1024w) |
|---|---:|---:|---:|---:|---:|
| 4096/1, 2048 | 9,688,529 → 9,167,702 (-5.38%) | 9,693,978 → 9,169,050 | 4,240 / 139 | 809,840 → 289,013 | 808,323,504 |
| 8192/1, 4096 | 9,433,513 → 8,900,113 (-5.65%) | 9,438,994 → 8,901,394 | 4,278 / 78 | 817,098 → 283,698 | 827,836,800 |
| 4096/0, 4096 | same as 8192 arm | same | same | same | same |

Per 4096-dual arm: remap entries 34,734,080 (same count written in C19, now
`mod191+add+cmp/sub` = 104,202,240 ops vs 34,734,080 adds; extra ~69.76M ops
incl. 289,013 dest mods); launches in unsel 4,240 identical (no extra
launch/barrier); latents/rows for shared/split unchanged. 8192 arm: 35,045,376
remaps / 105,136,128 new ops / 70,374,450 extra / 283,698 dest mods / 4,278
launches. Exposure is **layer20 476,377 (91.5%) + late 21-37 44,450, layers
2-19 = 0** (8192: 488,061 + 45,339; 21-37 4699..635; 38-39 0). So ratio-two
prefill is already handled by C19 split; rolling pays mostly on layer20 cr1
and late KV-only/full cones. Saved decode work ≈520,827×512=266.7M FP8/bf16
composites; extra ALU ≈69.8M small ops, net positive only if unpack is the
bottleneck (no DRAM/latency claim). No exposure if only cr2 prefill/split
arms are run — that is the disproof/caveat, not all tokens.

## Integration / next test

Apply from kernels root (`patch -p1 < roll191.patch`). Coordinator: HIP build
+ `test_runtime`/new host-vs-device parity, ISA audit (constant `%191` =
mulhi+shift, 2 rows in 191 wrap branch, no spill), then matched C19 vs NEW
cold 4096/8192 (layer20-heavy) with native greedy/sampled parity and
TTFT/prefill/decode tails. Unknowns: real GPU register/spill, wave divergence,
L2 traffic vs arithmetic saving; no hardware/weights/HIP run here.

## Reproduce

```
cd work/d218 && ./run.sh
```
Locks core7; 13.0 s, 247 MiB peak g++; g++/clang++ release identical,
UBSan identical (`-O1 -fsanitize=undefined`), replay identical. Separate
ASan+UBSan `-O1` identical in 16.8 s at 553 MiB (exceeds 450 cap so not in
default run). Inputs bound by `inputs.sha256` + pinned c19 manifest.
