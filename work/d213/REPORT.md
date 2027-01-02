# D213 | C | 2026-12-30 | CPU lock 2

**Decision:** Build and test the append-only layer-2 source bank host
prototype. All 11,160,420 checks pass (`results.txt`). Every selected BF16
bit, ordered/duplicate index map, device error word and API status matched C19
rematerialization on the tested synthetic fixtures. The bank preserves the
original 528-byte packed window conversion per layer and appends each complete
ratio-2 latent group once through the exact native 288-byte latent unpack.
Payload at 409,600 tokens is exactly 210,534,400 B; peak host RSS is
515,144 KiB (503.1 MiB), under 650 MiB. No GPU/native parity, no model speed
claim, and no lifecycle/cost ownership is claimed here.

## Inputs and source binding

Verified first with `sha256sum -c --quiet manifest.sha256`:

- `cycle/pinned/c19` manifest `e9826a8b6b086f2ebf6f71f2225dba9fe20740a755c9a25d40056f6934004d55`: OK.
- `compare-v1/a156` manifest: OK.
- `sources.sha256` checked in `cycle/pinned/c19/candidate`: OK.

Pinned source inputs and SHA-256:

```
ae97504c6a80c05e3dcb99203d94dd099fa61584f3cc31ef901f170a242f9e60  runtime/src/forward.cpp
dd208370b6fe75bf0df76c8037fe7d5e94d1051327cbe59af15028d501ef622f  runtime/src/runtime_internal.hpp
c8137382a4d82aec5aa8ba26debf32500171e7805f0366eb609ecd4c08f32cc5  runtime/src/runtime_ops.hip
fb7367e38bf2113d1de663479e6531ca41064a07f4974b242c4e8aecdc348acd  include/halomesh_kernels.h
f61cebe3238d0278088a02f2f2a447d4f9800680626f0d67111c9f9693704c7f  include/halomesh_engine.h
b97ed82bdcfc39ac2c39691b368696b716e7f73678773d3b98d1a1e9e2cae1ac  hip/pages.hpp
```

Source-bound mirrors:

- `runtime_ops.hip` 21-38 (`bf16`, `e8m0`, `fp8`, `fp4`), 1027-1034
  (`unpack_window_row`: 528 B -> 512 BF16), 1036-1047 (`unpack_latent_row`:
  288 B -> 512 BF16, `valid_latent_scale` 1..126, deferred NaN/kInvalidScale
  marker), 1049-1075 (`gather_latent` missing-page zero row and map -1),
  1534-1555 (`k_attn_kv_split_build`), 1556-1566 (`k_split_kv_indices`).
- `runtime_internal.hpp` 2339-2400 (`SplitKv`, `split_kv_layout`,
  `split_kv_plan`, `kSplitMinGain=2`), 2403-2421 (`split_kv_index`),
  2432-2497 (`SplitKvRun`), 202-245 (`LongKvBatch`, `long_attention_rows`).
- `forward.cpp` 1197-1210 (ratio-2 group count), 1233-1273 (pack completed
  groups), 1387-1429 (split request/caller). `gcount =
  (p0+cnt)/2 - p0/2` and group `g` ends at absolute token `2g+1`.

The 528-byte packed window conversion is retained per layer. Layer-2 source
groups are the native 288-byte packed FP4/E4M3 latent records; the bank stores
their 512 BF16 values (1024 B) plus a 4-byte signed map entry. The fixture
generator supplies raw packed records; native pack encoder arithmetic is not
reimplemented here (gap below).

## Falsifier status

| Falsifier | Expected | Observed |
|---|---|---|
| Selected BF16 bit parity vs C19 remat | exact equality | 13,931,520 selected rows compared in golden final chunk, 0 mismatches; all small/edge cases 0 |
| Ordered/duplicate index map | exact array equality | exact on all cases incl. identity/random/reverse/boundary/duplicate/unordered/future picks |
| Error status | equal raw device error + API status | exact match on selected bad latent scale (`HM_NONFINITE=3`, API `E_HIP`), unselected bad latent scale (0, OK), bad window E4M3/E8M0 (3, `E_HIP`), missing page (0, OK) |
| Native unpack arithmetic | exact mirror | bit tests pass for bf16 ties/NaN/sign, e8m0/fp8/fp4, 528 window probe, 288 latent valid/invalid markers |
| Stale generation / odd neighbor rejected | fail before consumption | guarded resolve returns `STALE_GENERATION` / `WRONG_NEIGHBOR`; unguarded negative control accepts stale/neighbor/map corruption |
| Rollback/reset/generation | no stale row exposed | odd valid_rows=321 rollback removes later groups, re-append bits equal C19; retag/reset stale reads fail; fresh generation appends |
| Guard/cache side effects | no guard writes | scratch bank/map/tmp/tail_map/indices and bank page guards intact on every layer, rollback, move and reset |
| One-source live payload | 210,534,400 B | exact `210534400`; meta 396,800 B; peak RSS 515,144 KiB < 650 MiB |
| Growing lengths under 650 MiB | joint peak < 681,574,400 B | max joint peak 484,789,244 B at N=409600; all smaller lengths lower |
| Source binding | pinned hashes unchanged | `sources.sha256` and both pinned manifests OK |

## Tested cases

- Golden split plan `p0=405504, count=4096, cr=2`: `use=1`,
  `win_span=4223`, `dense=159777`, `overflow=45023`, `split=164000`,
  `slots=209023`, `batch_rows=2109376`, `split_rows=209023`.
- C19 fault-boundary split plan `p0=327416, count=640`: `win_span=767`,
  `dense=163233`, `overflow=795`, `slots=164795`.
- Odd carry and chunks: counts 1, 2, 63, 64, 256, 512, 4096; starts p0=0,1,3;
  chunked 0..133 with sizes 1/1/63/1/64/1/2; chunk 1/63/64/4096 exercised.
- Picks: identity, random, reverse, boundary (dense-1/dense), duplicate,
  unordered, future/masked.
- Bad scales: selected latent scale (error), unselected latent scale (no
  error, `kInvalidScale` marker stored), bad window data E4M3 0x7f and bad
  window E8M0 255 (visible error), missing physical page (zero row, map -1,
  masked no error).
- Same-page moves: source physical page copied to a fresh slot and table
  repointed; bank page physically moved; all bits and map entries checked.
- Rollback: odd `valid_rows=321` truncation, guard check, re-append exact bits.
- Generation/reset: retag 21->22, stale 21 reads rejected, reset 23 clears,
  new append/resolve works; wrong generation and wrong-neighbor append/read
  rejected.
- Negative controls: unguarded resolve accepts wrong generation, wrong
  first_group, and corrupted map neighbor; flipping one bit of a selected bank
  row produces mismatches in the comparator. These prove the guard and bit
  checks can fail.

## Measured traffic and live bytes

Host elapsed for the full golden run (includes fixture preparation, 6 layers,
guards, index maps, selected-bit compare): **1.738 s**; `/usr/bin/time` total
**2.63 s**, max RSS **515,144 KiB**. Timing is host CPU only, includes guards,
and is not a model/GPU speed claim.

Golden final chunk (`p0=405504, count=4096`, 6 source-2 layers 2..7):

| Path | packed read B | BF16 write B | map write B |
|---|---:|---:|---:|
| C19 remat, 6 layers | 367,272,864 | 1,284,237,312 | 5,016,552 |
| Bank full one-source append (204,800 groups once) | 58,982,400 | 209,715,200 | 819,200 |
| Bank final-chunk append (2,048 groups) | 589,824 | 2,097,152 | 8,192 |
| Bank window rows, 6 layers (unchanged 528 B path) | 13,378,464 | 25,946,112 | 101,352 |

Golden selected-bit compare: 15,728,640 columns, 13,931,520 selected rows,
13,931,520 * 1024 B = 14,265,876,480 B compared, 0 mismatches.

Held-out cold growing lengths (chunks of 4096, count-only schedule exact from
the same layout/gcount formulas; full arithmetic verified on golden/small
cases; results.txt has all columns):

| N | bank used B | bank alloc+meta B | C19 packed read B | bank append+window packed read B | C19 BF16 write B | bank append+window BF16 write B | joint peak B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 2,105,344 | 2,109,312 | 16,515,072 | 13,565,952 | 37,748,736 | 27,262,976 | 9,015,168 |
| 32768 | 16,842,752 | 16,874,496 | 234,027,360 | 111,343,968 | 659,773,440 | 223,566,224 | 42,777,084 |
| 131072 | 67,371,008 | 67,497,984 | 2,296,270,944 | 446,582,880 | 7,473,272,832 | 896,204,160 | 158,084,604 |
| 262144 | 134,742,016 | 134,995,968 | 8,216,822,880 | 893,568,096 | 27,832,227,840 | 1,793,987,008 | 311,827,964 |
| 327680 | 168,427,520 | 168,744,960 | 12,536,053,344 | 1,116,794,304 | 42,843,543,552 | 2,241,779,072 | 388,699,644 |
| 372735 | 191,585,276 | 191,946,364 | 16,031,052,576 | 1,270,768,416 | 55,032,373,248 | 2,551,149,568 | 441,546,868 |
| 409599 | 210,533,372 | 210,931,172 | 19,209,106,368 | 1,396,423,008 | 66,137,524,224 | 2,803,538,944 | 484,787,188 |
| 409600 | 210,534,400 | 210,931,200 | 19,209,111,264 | 1,396,426,464 | 66,137,536,512 | 2,803,546,112 | 484,789,244 |

One-source estimate check: 204,800 * (1024 + 4) = **210,534,400 B**, matching
actual bank used payload at N=409600. The 8-sequence estimate from a156 is
5,052,825,600 B, far above the 650 MiB cap; this prototype stores one source
per sequence only and does not allocate 8 sources.

## Reusable interface for C native integration

`d213_bank.cpp` defines the host interface. Proposed native shape:

- Page = 64 completed ratio-2 groups: `uint16_t bits[64][512]` (65,536 B),
  `int32_t map[64]` (256 B), page metadata `{uint64_t generation; uint32_t
  first_group; uint32_t count;}`. Payload 65,792 B/page; 3,200 pages =
  210,534,400 B. Add per-page guard words in host/prototype; native can place
  metadata/guards in a side array to keep the payload exact.
- `map[slot]` stores canonical group index for valid rows, `-1` for missing
  source page (row zero, masked index), `-2` (`kInvalidScale`) for malformed
  latent scale (row contains native 0x7fc0 NaNs). Resolve rejects `map < -2`
  or `map >= 0 && map != group`.
- `append_group(gen, group, packed_288_or_null, present, counters)`: requires
  `group == group_count`; requires page generation/first_group/count match;
  unpacks deferred via exact `unpack_latent_row`; appends only complete
  groups. Layer 2 calls it after `hm_kv_pack_pages` for the `gcount =
  (p0+cnt)/2 - p0/2` groups completed in that chunk (or over all chunks once
  per source).
- `resolve(gen, group, view, counters, guard=true)`: checks current bank
  generation, page generation, `first_group == (group/64)*64`, slot count,
  map neighbor; returns row bits + map marker. Guards must stay enabled in
  production; `guard=false` exists only for the negative control.
- `rollback(gen, keep_groups, counters)`: truncates to complete groups valid at
  rollback row (keep `floor((p0+valid_rows)/2)` groups for a sequence from 0),
  clears removed slots, leaves kept rows untouched; re-append after rollback
  is bit-identical. `retag(old,new)` updates page generations; `reset(new)`
  frees pages and starts empty at a new generation.
- `move_page(gen, logical_page, counters)`: copies/moves a bank page to a new
  physical slot and updates the directory; source page moves update the page
  table independently; group-keyed bank rows stay valid.
- Native split integration: window rows still unpack from the 528-byte packed
  window per layer into slots `[0,win_span)`; completed groups resolve from the
  bank and map to slot `win_span + group`, matching C19's dense and overflow
  slot numbering (`split + o == win_span + dense + o == win_span + group`).
  A split-base attention row select can use window base and bank base, or copy
  into the lane bank if the existing kernel requires contiguous rows; the
  host counts direct-resolve traffic, so a copy-back would add traffic and
  must be counted separately.
- Invalid marker behavior must stay deferred: malformed latent scales are
  stored in the bank and only reject when a causal query actually selects the
  group (`kInvalidScale` -> `HM_NONFINITE=3`, output index -1); unselected bad
  groups must not error. Window malformed values remain immediately visible
  because every `win_span` row is unpacked each layer.

## Gaps and uncertainty

- L3 host synthetic verification only. No GPU/HIP kernel, no target hardware,
  no real weights, no native arithmetic parity on GPU, no model baseline, no
  qualified speedup. Native GPU parity remains unproven.
- Golden final-chunk bit comparison and small cases execute full arithmetic;
  growing-length table is count-only over the exact schedule/gcount/layout
  loops (no per-value unpack executed there) and excludes index/attention
  traffic except where reported in golden/small cases. Index/remap/selected
  traffic is equal between routes when indices match; bank metadata guard
  reads are extra and reported separately in counters, not netted out.
- The packed-page producer (`hm_kv_pack_pages`) is not reimplemented; fixtures
  are raw synthetic packed bytes, including injected invalid scales. Native
  pack arithmetic and real page allocator/lifecycle are owned elsewhere.
- `maxrss` includes process/runtime overhead and simultaneous C19+bank
  comparison buffers; tracked payload at 409600 is exactly 210,534,400 B and
  joint tracked peak is 484,789,244 B. No concurrency, multi-sequence bank
  directory, RDMA, or page-recycling stress was tested; 8 sequences cannot fit
  under 650 MiB (5,052,825,600 B) and need a separate lifecycle/budget decision.
- No commit, no deployment, no approval, no review authority.

## Named next test for coordinator C

Take the page layout and guard rules above into the native split path and run
a GPU/HIP parity test on synthetic packed pages for the golden plan
`p0=405504, count=4096` and the fault boundary `p0=327416, count=640`:
compare C19 remat vs bank direct-resolve for every selected BF16 bit, ordered
index map, `HM_NONFINITE` selected/unselected bad scale, missing page, odd
carry, rollback/retag/reset and page move. Separately hand the lifecycle and
memory-budget question (single-source 210,534,400 B vs 8-sequence
5,052,825,600 B under 650 MiB) to the independent lifecycle/cost owner.

## Scans

- `ml_redflag_scan.py --files d213_bank.cpp PLAN.md REPORT.md`: 1 CHECK
  (`NAN_MASK`, `d213_bank.cpp:113` `isfinite` reject) — **Justified**: exact
  mirror of `runtime_ops.hip` `unpack_window_row` nonfinite rejection; the
  nonfinite path is tested explicitly, not dropped.
- `find_litter.py d213_bank.cpp PLAN.md REPORT.md`: 2 suspicious-file
  candidates (`PLAN.md`, `REPORT.md`) — **Justified**: both are explicitly
  required deliverables of this dispatch.


## Reproduction

From this folder (`work/d213` in the isolated checkout), with pinned c19 and
a156 available:

```sh
set -eu
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384 -v 700000
sha256sum -c sources.sha256   # run inside cycle/pinned/c19/candidate
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 \
  taskset -c 2 g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
  -fno-fast-math -ffp-contract=off d213_bank.cpp -o d213_bank
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 \
  taskset -c 2 /usr/bin/time -f '%e s %M KiB' ./d213_bank > results.txt
```

Artifact hashes before this report (manifest.sha256 binds all final files):

- `d213_bank.cpp` a76c0b4881576f48531706dd2c01ac0cbc10156702f38aa56e09e3b4bbe88ef0
- `d213_bank` 79f7f82116abd7996a8cf7ed06b5ea6e0ae54354d61d2900b3efaeba08abe457
- `results.txt` dd37bab35c36a5426f168b547b55f41e37339e69e2bfb6197c69b9b4d6ce53ba
- `sources.sha256` b48e6e9f60fc52f8ec93d5d56529bbdf5922acafd570169c3d813502efcfad4c
- `PLAN.md` aa888339365ead8f97c79ae50d7c3d147ba0abc420b76727e0e252cd74acdf5b

Compiler: g++ (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3). No target code
changed; only `work/d213` artifacts created.
