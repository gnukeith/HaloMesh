# D252 | C | 2026-12-30 | C20 rolling prefill vs next cache read

**Decision.** The actual C20 producer (`k_attn_kv_build_batch` with `roll`/`roll_first`
plus the C19 split and C20 single-decode producers) is bit-exact and failure-consistent
against the actual downstream cache reader on the tested matrix. `d252` passes
**134 checks, 0 failures**. No overwritten value, missed failure flag, or extra read
beyond the authorized visible window was observed for `roll191`; the deliberate
`roll190` mutation was rejected in every roll-active span-191 case. This is an L1 exact
arithmetic + L3 host integration fixture for coordinator C, not a review, GPU run, or
speed claim.

## Inputs, binding and source anchors

All supplied inputs were accessible and verified before work with `sha256sum -c --quiet`
(no missing input, no sibling workspace accessed):

- `cycle/pinned/c19` manifest OK: `e9826a8b6b086f2ebf6f71f2225dba9fe20740a755c9a25d40056f6934004d55`
- `cycle/pinned/c20` manifest OK: `161a18901922f8700eec65bff94d05abdef614c6a0a65786665fe8e536f1d2fa`
- `compare-v1/d218`, `d214`, `d213`, `d215` manifests OK.
- `inputs.sha256` binds c19/c20 manifests + patches, the c20 producer/consumer/page/format
  source, `test_runtime.cpp`, `test_split_kv.cpp`, and the d213/d214/d215/d218 records.
  `d252/run.sh` rechecks these and both pinned manifests on every run.

Source anchors read (C20 candidate unless noted):
- `runtime/src/forward.cpp:1105-1116` (`stable`/reuse tag), `:1176-1188`
  (`window_build_temp`/`window_ring_update`), `:1240-1275` (group count, page writes),
  `:1323-1380` (shared/selected branches), `:1383-1463` (SplitKv dispatch + unselected
  rolling branch `roll=!selected`, `roll_first=(off==0)`, `pa.n=roll_kv_slots`);
  `:1465-1505` (single decode).
- `runtime/src/runtime_internal.hpp:202-239` (`kRollKvRows=191`, `long_attention_rows`,
  `LongKvBatch`, `roll_kv_slots`), `:2330-2500` (`SplitKv`, `split_kv_plan`,
  `split_kv_index`, `SplitKvRun`), `:2580-2600` (`attention_kv_build_batch` decl).
- `runtime/src/runtime_ops.hip:1027-1080` (`unpack_window_row`, `unpack_latent_row`,
  `zero_kv_row`, `gather_latent`), `:1289-1485` (`window_temp/update`,
  `k_attn_kv_build`), `:1488-1585` (`k_attn_kv_build_batch`, split build/index),
  `:5468-5495` (host wrappers).
- `hip/pages.hpp:14-25,39-46,70-90` (`attention_keys`, `same_attention_keys`,
  `attention_index`, `attention_row<Split>`, page locate), `hip/attention.hip:1-230,
  280-445` (`attention`/`attention_heads` visible-key scan and split base select),
  `hip/attention_prefill.hpp:1-300`, `hip/cache.hip:1-130` (`group`/`pack_pages`),
  `hip/formats.hpp:68-210` (BF16/E8M0/E4M3/E2M1 and encode/decode).
- `include/halomesh_kernels.h:245-248` (page geometry/source enum),
  `runtime/src/workspace.cpp:8-13,59-169` (scratch layout; `tmp_bf16` 64 MiB, bank/map
  slices, separate `attn_idx_batch`).

## What the fixture implements

`d252.cpp` is a single host C++20 source mirror + independent scalar oracle:
- **Producer mirror:** exact `LongKvBatch`, grid ownership/window wrap/index layout,
  window/pick writes, zero rows, page gather, split layout/map/remap, single decode,
  `window_ring`/`window_tmp`, exact page pack (`pack_latent_group`/`pack_key_group`),
  group completion/page allocation and `roll_first=(off==0)`.
- **Actual downstream consumer mirror:** per-row ordered scan of `width` columns with
  `attention_index`/`visible` bounds (`k < -1 || k >= n` rejects), `attention_row<Split>`
  base select, and reads of all 512 raw BF16 words of every visible key (head-0 cache row;
  other heads repeat identical cache addresses). A read is rejected as unauthorized if it
  is outside the exact ordered visible slot list, wrong base, overwritten, or beyond `n`.
- **Independent oracle:** separate LUT built from independent IEEE/FP4/E4M3/E8M0/BF16
  arithmetic, separate page-content synthesis, and independent slot/visibility/error
  expectations. `codec` exhausts all 65,536 FP8×E8M0 window pairs (64,210 finite),
  65,536 latent byte×scale rows, all 65,536 raw BF16 words through 191-row wrap maps, and
  signed `+0/-0` propagation.
- **Continuation state:** 128-slot packed window ring, window temp, logical→physical page
  table, materialized/written-row masks, exact sparse page bytes (288 B latent + 68 B key),
  ratio-2 pair carry (`gcount=(p0+cnt)/2-p0/2`), group count, page-row count and state hash.
- **Arms compared on identical inputs:** `original` (base: no split, batch `roll=false`),
  `C19` (pinned c19: split where planned, batch `roll=false`), `roll191` (pinned c20 actual:
  split where planned, unselected batch `roll=true`, `kRollKvRows=191`), and deliberate
  `roll190` (`Cap=190`, expected to fail roll-active span-191 cases).

Pure-function optimization: immutable synthesized page rows are exact-unpacked once and
memoized; materialized/written/mutated pages are never memoized. Every per-incidence logical
unpack/write/traffic count is still counted as if executed by the kernel. Host wall time is
reported separately and is **not** device time.

## Scenario coverage and observed status (all PASS)

| Area | Cases / observed result |
|---|---|
| Codec + pages | 65,536 window pairs, 65,536 latent rows, 65,536 raw BF16 words, signed zero, page pack/read PASS |
| p=127/128/191 | `cr0` p127/128/191 roll191 PASS and `roll190` REJECTED (span 191); `cr2` p127/128/191 and `cr1` p191 roll191 PASS; single-decode p127/128/191 PASS. Note `long_attention_rows` selects 32-row chunks at low p for cr1/cr2, so span is 159 and 190 cannot alias there; the deliberate 190 error is still exercised at p127/128/191 via cr0 span 191. |
| Tails / boundary positions | p=2048 counts {1,2,31,32,33,48,63,64,65,97,113,129,200} cr2; roll191 PASS; roll190 REJECTED whenever a 64-row span-191 chunk exists (c≥64), otherwise no alias (c<64) |
| p=405504 / 409599 | split ratio-2 `405504,1024` PASS; rolling ratio-2 `405504,1024` dist=1 PASS, roll190 REJECTED; roll ratio-2/ratio-1 `409536,64` covering 409536..409599 PASS, roll190 REJECTED; single decode at p=409599 cr1/cr2 PASS |
| Last two 4096-row prefill tiles | `split_r2` pair (p0=401408 then 405504, cr2 split route) PASS all 4096 rows each; `roll_r1` pair (cr1 ordinary rolling) PASS all rows each; `roll_r2_dist` pair (cr2 split-disabled distributed route) PASS all rows each; roll190 REJECTED on first roll-active chunk of each rolling tile; last tile ends at p=409599 and each tile's 4096 rows were read in order |
| First 1,2,8 decode steps | After each full-tile scenario, 8 sequential single-token decode steps p=409600..409607; checkpoints at steps 1,2,8 all PASS with ring=1, pair=1, expected groups (`204800/204801/204804` cr2; `409601/409602/409608` cr1), page rows (`4096/4097/4100` cr2; `8193/8194/8200` cr1 incl history), and state hashes |
| Batch decode 2/8 rows | p=409600, selected and forced-unselected, cr1 PASS |
| Routes with shared scratch | selected→unselected→selected and split ratio-2→ordinary ratio-1 (reusing `tmp_bf16`/`attn_idx_batch`/bank/map on the same scratch across calls) PASS for original/C19/roll191; roll190 rejected in the unselected/ordinary spans |
| Fault flags | new-row E8M0=255, new-row FP8 NaN, retained halo E8M0=255, batch latent scale 0, split selected latent scale 0 → error observed on all routes; split unselected invalid dense group → deferred `-2`/`-1` mapping and no error PASS |
| Missing/mutated page | missing first page produces zero row + index `-1` and no error; mutated missing page then restored group 0 with fresh packed bytes is read fresh (no stale cache) on roll191/original/C19; split missing page 0 PASS |
| Map boundaries | logical pages 8191/8192, shared/split index `-1/-2/0/n-1/n` boundaries PASS; consumer valid view = exact 3 visible keys; extra masked read, raw `-2`, overwritten word, aliased index-in-KV, missed failure parity all rejected |

### Original/C19/roll191 comparison nuance

All three arms match the independent per-route oracle and each other on every non-fault
case (visible-key sequence, slot/base mapping, all 512 BF16 words for every visible key,
error parity, state hash). In the injected **split-selected invalid-scale** fault,
`original` batch keeps the invalid row visible with `0x7fc0` words while C19/roll191 split
mask it with `-1` after rejecting in `k_split_kv_indices`; both report the error. Hence the
traffic aggregate shows `original` 22,985,225 visible keys vs `C19`/`roll191` 22,985,223
(+2 keys = one fault case's batch NaN row); normal-case per-row counts are identical and
explicitly asserted equal across arms.

## Roll190 error evidence

`results.txt` ends with:
`roll190_first_reject=window_slot_alias row=189 col=0 detail=0 word_mismatch=1 rows=1`.
The deliberate `Cap=190` mutation both collides window positions separated by 190 and
produces an actual overwritten BF16 word mismatch at the consumer read, not only a
structural count. `roll190` is rejected on p127/128/191 cr0, p2048 tails ≥64, p400064,
p405504 rolling ratio-2, p409536 cr1/cr2, and every full rolling tile; the early-stop
`roll190` counters in `results.txt` are partial rejection-run counts, not comparable
arm totals.

## Logical counts and cache traffic (separate from physical device time)

Deterministic aggregate counters over all executed fixture calls; prep kernels are counted
per arm execution as the fixture runs them, so they duplicate across arms/cases and are
logical counts, not unique device launches or unique global page writes. No GPU/device time
is measured or claimed (`device_time=unknown_host_only_no_device_claim`).

| arm | kernel calls (win/ring/pack/prod/remap/cons) | win rows | pick rows | KV write bytes | map writes / bytes | page groups / rows / bytes | visible keys | BF16 words compared |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 1864 (85/85/406/644/0/644) | 118,392 | 18,340,672 | 18,902,081,536 | 23,060,288 / 92,241,152 | 23,467 / 23,467 / 8,354,252 | 22,985,225 | 11,768,435,200 |
| C19 | 1872 (85/85/406/428/224/644) | 90,960 | 12,514,520 | 12,908,011,520 | 24,589,520 / 98,358,080 | 23,467 / 23,467 / 8,354,252 | 22,985,223 | 11,768,434,176 |
| roll191 | 1872 (85/85/406/428/224/644) | 47,588 | 12,514,520 | 12,863,598,592 | 24,589,520 / 98,358,080 | 23,467 / 23,467 / 8,354,252 | 22,985,223 | 11,768,434,176 |
| roll190 | 298 (18/18/226/18/0/18) | 3,438 | 491,520 | 506,836,992 | 638,976 / 2,555,904 | 14,284 / 14,284 / 5,085,104 | 18 (1 per rejection case) | 9,216 (accepted reads before rejecting reads) |

Notes: `rows=36,920` consumer rows per complete arm; `kv_write_bytes` counts window and
pick row writes at 1024 B each (including zero rows); map writes count every index/map int32
write at 4 B; page bytes count 288 B latent + 68 B key per completed group. Physical page
pool is sparse/synthetic; max materialized page count is bounded by the active tiles/pages,
and peak RSS is 286,956 KiB. This is not a bandwidth, latency, or speed measurement.

## Cost, exactness, uncertainty

- Deterministic result: `RESULT checks=134 fails=0 PASS`; `run.sh` recompiles and verifies
  `g++` output equals `results.txt` and `clang++` output equals `g++` output.
- Toolchain observed: g++ 16.2.1 20261029, clang 23.1.8; flags
  `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
- Host cost (includes fixture setup, all checks, state hashes, cleanup; excludes compile):
  latest direct run **8.20 s, 286,956 KiB max RSS**; `run.sh` g++ run **8.71 s**,
  `run.sh` total including g++/clang++ compile+run+checksum checks **~30 s**.
- UBSan (`clang++ -O1 -g -fsanitize=undefined -fno-sanitize-recover=all`, release FP flags,
  1 core, 450 MiB virtual cap): output identical to `results.txt`, **11.11 s**, 287,164 KiB
  max RSS. ASan was not run under the 450 MiB virtual cap.
- Exactness level: L1 exact source-mirror arithmetic/LUT proof + L3 host source-derived
  integration. No approximation of target arithmetic or weights.

## Gaps and explicit unknowns

- No HIP build/execution, no GPU/ISA/register/spill/LDS/L2 timing, no native weights,
  no full model, no greedy/sampled model parity, and no physical device time. Real hardware
  behavior (including `%191` modulo cost/ISA, wave divergence, cache traffic vs arithmetic)
  remains unknown.
- Consumer models the cache-read/index/base/word path and bounds/failure semantics; it does
  not execute WMMA/attention softmax arithmetic, so attention output bit parity is not
  claimed. One head's cache row is read per visible key because all heads repeat identical
  cache addresses.
- Top-k lists, window packed rows, latent/page content and compressor outputs are synthetic
  deterministic fixtures, not the real model selector/weights or a full 409,600-token
  history. History before p0=401408 (and other standalone p0 seeds) is represented by a
  seeded ring/page-table/synthetic-page state; only last two tiles, decode continuation and
  listed edges are simulated.
- Single decode models default `attention_kv_build` (`tier1_fusions=false`), not the
  optional `HM_TIER1_EAGER_FUSIONS` `decode_kv_prep_m1`/`attention_kv_build_direct` path.
  Selected-branch `reuse=true` (cross-layer tag reuse) is not exercised; selected tests use
  full rewrites (`reuse=false`) and focus on route/scratch transitions.
- Page pack arithmetic mirrors source and page writes are verified byte-for-byte against
  source pack recomputation/masks; independent brute-force quantizer encode verification is
  not duplicated here (d213/d214 records own pack/lifecycle checks; this fixture exhaustively
  verifies unpack/reference LUTs and reads written rows through the independent LUT).
- No graph/multi-run/distributed-rank execution; `distributed=true` is used only to disable
  the split route on ratio-2 rolling cases.

## Integration handoff and next named test for coordinator C

Artifacts in `work/d252` (no tracked/source edits, no commit): `PLAN.md`, `REPORT.md`,
`d252.cpp`, `d252` binary, `run.sh`, `inputs.sha256`, `results.txt`, `manifest.sha256`.
Reproduce with `cd work/d252 && ./run.sh` (locks core 1 via `flock .../limits/1 taskset -c
1`, verifies pinned inputs, compiles g++/clang++ temp binaries under `work/d252`, compares
output to `results.txt`). Coordinator integration: adopt this fixture as the C20 rolling
read regression matrix and run the GPU/HIP build separately; do not deploy from this host.

Named next test for coordinator C: **`next-c-roll191-device-parity`** — build pinned c20
candidate on the dev/device build machine, run existing `test_split_kv*` plus a device
parity translation of this matrix on synthetic packed pages (last two 4096-row tiles,
first 1/2/8 decode steps, split→ordinary/selected→unselected, missing first page, bad
scales, signed zero), compare native greedy/sampled parity and matched TTFT/prefill/decode/
queued/traffic/timing against original and C19, and audit ISA for `%191` lowering/spills and
`roll_first` launch geometry. Independent review remains required before any merge.

## Artifact hashes before manifest finalization

```
PLAN.md       42b10c2bae81bb64a5b73c75b307251d690707f81865261fe73f5c684d4dcf58
d252.cpp      6226190f24804efc71d1f274ea31dfe06b8a9ef3612cfff630cfe1055d836169
run.sh        5486d7fec1474b2c49b3c1300dae3b4b642b4ed58793f6084045b0b81983516d
inputs.sha256 490aa386601cd57a3a8fff4d836922eaae592a9ef8103d6459411d3e9c42cb62
results.txt   45e90dacbaa47a2d1e5108d323b6a9a8e56d4ed12ab4182b3b4cca47c4506fb0
d252 binary   36d48099732f457f35d3c5afa84790987c5241036451b87d66ea4570ad7663b7
```
(After writing this report, `manifest.sha256` binds all final files; re-verify with
`cd work/d252 && sha256sum -c --quiet manifest.sha256`.)
