# D168 REPORT — published routed W2 -> A139 HMNL panels

**Verdict: mapper/reference implementation passes host differential, inversion,
corruption and exception-tag checks; production routing remains BLOCKED because
the M loader and A139 device contract do not match and no supplied source
defines the required cross-rank reduction.** Evidence level L1 source/math +
L3 synthetic host tests. No hardware, HIP build, payload, network, service,
tracked edit or speed claim. All artifacts are in `work/d168`.

Reproduce from the cycle directory:
`CYCLE_ROOT=<read-only parent cycle> bash work/d168/run.sh`.
`inputs.sha256` pins 36 read-only inputs; `manifest.sha256` pins deliverables.

## 1. Decision, references and rival hypothesis

- **Decision:** implement a streaming, byte-invertible mapper from the actual
  published routed W2 transport layout (`[N, K/2]` low-nibble-first E2M1 codes,
  `[N, K/32]` linear E8M0 scales) to A139 HMNL v1 records, with complete host
  validation, inverse and failure/lifetime rules. Test conditional layouts for
  a 3-rank K split `75/75/74` and for a single full-K record if A139's
  `G_MAX=75` launch contract were separately changed. Do not enable production.
- **Original path:** published routed expert W2 -> M loader rank-local byte spans
  -> (missing) panel conversion -> A139 `hm_w2_nm_fast8<75>` panel reader.
  A139 `w2.hip` requires one HMNL v1 record per slot, `G<=75`, host validation
  and an immutable complete buffer until stream completion (`compare-v1/a139/REPORT.md:14-17`,
  `w2.hip:20-102`).
- **Strongest qualified references:** A139 HMNL v1 fast8 kernel and host
  contract; D145 HMNL v1 layout/header/corruption implementation and memory
  accounting; D142 native MXFP4 dequant and unresolved backend gaps; M loader
  binding/rank/span rules; official ML5 published transport/CuTe note; P flash
  header-only geometry. All are read-only inputs.
- **Hypothesis vs rival:** H1: the loader's published linear bytes can be
  mapped to A139 panels without changing weights or arithmetic, and a
  `75/75/74` K-shard is a faithful production bridge. Rival: the loader already
  emits usable rank-local device bytes, or full native `G=224` fits A139, or
  shard partials combine to the native full-K output. Tests below disprove the
  rival and show the conditional options; production stays blocked on the
  unproven input/TP contract.
- **Conditions for improvement:** any future speed claim needs (a) an
  authorized loader -> panel path, (b) exact native reduction/parity including
  rank splits and all scales/padding, (c) matched dense control and complete
  critical-path measurements (TTFT, decode, prefill, overhead, failures). For a
  phase fraction `f`, local speedup `s`, added normalized cost `h`, the
  fixed-overlap whole-step factor is `1/(1-f+f/s+h)`; per committed token with
  baseline/candidate commits `b,c` and step time ratio `r` it is `c/(b*r)`.
  No `f,s,h,b,c,r` is measured here and no speed is claimed.
- **Evidence level / next consumer:** L1 (source and byte math) + L3 (host
  executable tests). Next consumer: **Coordinator E**, to settle the K-shard
  vs single-record launch contract, loader ownership, and reduction order, then
  authorize a cross-build and device differential. No formal review or approval.

## 2. Native geometry and source contract

### P flash headers (headers only, no weights)

`check_headers.py` bounds-checks and parses only the 13 header-only `.bin`
captures (`8-byte length + JSON`, file length equals `8+header_len`) and
`neurons/params.json` (no payload bytes). Output in `results.txt` header audit:

- `params.json`: `dim=5632`, `n_layers=92`, `hidden_dim=22528`; pattern
  `M-M-M*EMEMEM...` (`M=40`, `*=12`, `E=36`, `-=4`) gives 36 main MoE layers,
  4 dense FFN layers (indices 1,3,89,91) and 1 MTP layer (`params.json:2-3,43-50,77-78,99`).
- 13 files, 77,432 tensors total; every tensor offset length equals
  `shape_product * dtype_bytes` (U8/BF16/F32).
- Routed W2: 37 MoE layers (36 main + MTP 0) x 512 experts = **18,944 experts**.
  Each `layers.<p>.experts.<e>.w2.weight` is U8 `[1536, 3584]` = 5,505,024 B;
  each `.w2.weight_scale` is U8 `[1536, 224]` = 344,064 B; total per expert
  **5,849,088 B**. Total routed W2 native bytes **110,805,123,072**
  (main 36: 107,810,390,016; MTP: 2,994,733,056).
- Whole checkpoint tensor bytes (header offsets, all tensors): **258,257,436,246**
  (240.521 GiB); routed W2 is 42.90% of it. Dense BF16 W2 (4 layers) is
  1,015,021,568 B; shared BF16 W2 (37 layers) is 2,987,393,024 B; combined W2
  context 114,807,537,664 B.

Native geometry: `N=1536` rows, `K=7168` packed columns = **224 blocks of 32**;
each block is 16 packed bytes and one E8M0 scale per row. Weights are linear
`[E, N, K/2]`; scales are linear E8M0 `[E, N, K/32]`; low nibble is `k=2q`,
high nibble `k=2q+1`; E8M0 scale 0 is `2^-127` (`0x00400000`) and 255 is
infinity in dequant (`neurons/vllm-ocp_mx_routed_dequant.txt:91-100,127-138`;
`compare-v1/d142/REPORT.md:70-82`; `vllm-ocp...` low nibble first).
Official serving then converts scales to a CuTe 6D MMA layout, requiring
`rows%128==0` and `blocks%4==0`, zero-padding smaller shards; FP4 codes are not
reordered (`neurons/official-mxfp4_routed_experts.txt:59-95,302-320`). That is a
third layout, distinct from both published linear and A139 HMNL panels.

## 3. Loader vs device layout mismatch (explicit source)

M loader bindings (`e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp`):

- Expected routed W2 shapes are built from `spec.expert_hidden/2` and
  `spec.expert_hidden/32` (`450-466`), yielding published `[1536,3584]` /
  `[1536,224]` as above. Every expert tensor is bound `OWN_EXPERT_SPLIT` with
  arguments `axis=0, unit_kind=3, unit_count=spec.n_experts=512` (`451-466`,
  MTP `562-577`). The `3` is **unit_kind = expert**, not a rank count.
- `shard_ranks(ranks)` for `OWN_EXPERT_SPLIT` assigns whole experts: for 3
  ranks, `512/3 = 170 rem 2` -> **171/171/170 experts**; each expert emits one
  full-tensor native span (`1063-1078,1195-1199`). `verify_spans` requires every
  expert's weight and scale to stay on the same rank (`1149-1157`).
- K-sharding is not expressible through the binding:
  `override_own(OWN_COL_SPLIT)` refuses expert scale tensors (`856-863`,
  "refusing to split the scale axis: E8M0 blocks cover 32 unpacked elements");
  a column split of weight bytes would use `unit_size=1`, `3584/3 ->
  1195/1195/1194` bytes, which is **not 16-byte group aligned** (`861-874`).
  Therefore the loader cannot produce aligned per-group K shards
  `[75,75,74]` (`[2400,2400,2368]` K elements) for A139.
- Header-only captures cannot supply payload bytes: `fetch` returns
  `ST_ERR_STATE` when `shard.header_only` is true (`1276-1297`). The supplied
  P headers therefore establish geometry only; no real bytes were read.

A139 device contract (`compare-v1/a139/w2.hip`): one HMNL v1 record per slot
(`header[128]` + `G` blocks of `scale[ss] + 32 nibble columns[cs]`;
`27-29`); `G<=75`, `1<=N<=1000000`, `32(G-1)<K_live<=32G` (`92-102`); explicit
`<75>` instantiation (`111-113`); scale 255 rejected even on dead blocks
(`36-38`); activation/mask/nonfinite validation (`39-64`); status tags
`shape=1, activity=2, scale=4, result=8` (`12,100,108`); `w2.hip` performs **no**
header/CRC/FNV/padding validation, so the host must validate (`a139/REPORT.md:14-17`).
D145 defines the HMNL v1 header/stride/padding rules (`w2_neuron_layout.cpp:70-84,87-117,119-181`).
Our validator follows that contract (including the D145 FNV basis/prime) but
checks `G` bounds before `G*32` multiplication, fixing the ordering noted in
`a139/REPORT.md:15`; corruption test `dims_too_large` pins the order.

**Mismatch result:** M loader provides full native `G=224` experts on
171/171/170 expert-split ranks with linear scales and no HMNL header/panels;
A139 accepts at most `G=75` per record and requires pre-built HMNL panels. A
single full expert `G=224` called through `hm_w2_nm_fast8<75>` returns
`shape=1` (test `cond_fullG_rejected_by_a139_gmax75`). Thus the production input
contract is unproven and production is blocked.

## 4. Implemented mapper, K-shard alignment and conditional options

`d168_mapper.hpp` (header-only C++20, no device code):

- **Published geometry:** `NativeView` holds exact-size linear weight
  `[N, G_total*16]` and scale `[N, G_total]`; `split_k_groups(total_k, ranks,
  g_max)` balances contiguous group ranges. Production
  `total_k=7168, ranks=3, g_max=75` -> ranks `[0,1,2]`, starts `[0,75,150]`,
  groups `[75,75,74]`, `K_live=[2400,2400,2368]`; all shards satisfy the A139
  bounds. Group alignment corresponds to weight byte offsets
  `group*16 = [0,1200,2400]` (lengths 1200/1200/1184) and scale byte offsets
  `[0,75,150]` (lengths 75/75/74), so each scale block stays attached to its
  16-byte weight group. Tails (synthetic K not divisible by 32) place the
  partial block only in the final shard.
- **Streaming map:** `map_shard` reads each native scale/weight byte once and
  builds one HMNL block at a time in a reusable `block_stride` scratch buffer
  (26,112 B at N=1536). It writes the record directly; no native mirror, full
  transposition buffer or second layout exists. Scale panel is `[N]` bytes
  padded to 128; each of 32 code columns stores row-pair nibbles (even row low,
  odd row high), padded to 128; all padding zero. It writes a full HMNL v1
  header (magic/version/hdr/align/rank/N/G/K_live/body_size/strides, body FNV64,
  CRC32). FNV is updated in block order while building, so mapping needs no
  extra body validation pass.
- **Inverse:** `unmap_shard` runs deep validation (`body_fnv64` plus structural,
  length, stride, expected rank/N/G/K_live and padding checks) **before**
  writing native output; on failure it returns false with destination
  untouched. Exact inverse restores both linear weight and linear scale bytes,
  including scale 0/255 and K-tail nibbles.
- **Validation classes:** magic, version, hdr/align, flags, rank, reserved
  bytes/fields, CRC32, dimensions, `G` bound before multiply, K_live bounds,
  stride/body fields, size exactness, scale/col padding, odd-N high nibble,
  deep FNV64. CRC/FNV are integrity/typo checks, not authentication; A139
  report requires host origin checks.
- **Lifetimes/publication:** build into private staging; validate all records
  deep and check inverse vs source; only then publish. On any failure discard
  the whole batch, clear staging/scratch, keep old layout/native untouched, no
  retry/fallback. Inputs and published records stay immutable until dispatch
  completion; native storage is reclaimed only after validation. Host must
  additionally check non-null, alignment (128), non-overlap, checked allocation
  sizes/products, device/grid limits, slot identity and stream completion
  (`a139/REPORT.md:14-17`); CPU tests do not cover HIP runtime semantics.
- **Conditional `75/75/74`:** layout roundtrip/inverse and per-shard A139 host
  replay pass for all 4 FP denorm modes and all tested dimensions. However
  A139 partials use **local** `g%8` wave grouping, whereas full native G=224
  fast8 uses **global** `g%8`; rank starts 75 and 150 shift lane phases by 3
  and 6. On a synthetic N=65 full-K case, seed 377815040, combining three
  shard partials differs from full native fast8 on **51/65 rows** for both
  `(p0+p1)+p2` and `p0+(p1+p2)` (`results.txt` INFO line). No supplied source
  defines the production cross-rank reduction order (official ML5 routes
  expert output through `tensor_model_parallel_all_reduce` at
  `official-moe.txt:421-428`, but expert-internal MMA accumulation is
  unresolved per `compare-v1/d142/REPORT.md:86-113`). A sharded design needs an
  explicit native TP/reduction contract; production is blocked.
- **Conditional full-K single record (`G=224`):** mapper configured with
  `g_max=224` and host replay of `hm_w2_nm_fast8<224>` produce a single record
  and match the full-K oracle bit-for-bit in the tested synthetic case, with
  exact inverse (`cond_fullG_*` tests). This requires a **new explicit template
  instantiation and changed launch contract** (A139 source only instantiates
  `<75>`), plus header/launch review; it is not production. It would save 256
  header bytes/expert vs three records (4,718,592 B main 36 layers;
  4,849,664 B all 37 layers).

## 5. Tests, negative controls and observed results

`run.sh` verifies 36 input checksums, runs `check_headers.py`, builds/runs the
host test with g++ and clang++ under strict FP flags
(`-ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`), runs Clang
ASan+UBSan, and runs five mutation controls. Final output in `results.txt`:
`RESULT: PASS checks=384 failures=0` three times (g++, clang++ 23.1.8, and
sanitizer), plus five `MUTANT PASS` lines and `ALL D168 HOST CHECKS PASS`.
Host test execution is ~1.3 s; full `run.sh` including g++/clang++/sanitizer
builds and five mutants takes under a minute here; no binaries or scratch
retained.

Coverage (synthetic bytes only; low generated volume, one core/lock):

- **Geometry/splits (27 checks):** 75/75/74 starts/counts/K_live, byte
  alignment, rejecting bad ranks/total_k/empty shard/`g_max`, tail split
  150/2 -> [3,2] K_live [96,54], loader 512/3 -> 171/171/170 and weight
  3584/3 -> unaligned 1195/1195/1194, native 224 > G_MAX 75.
- **Roundtrip/padding (130 checks, 10 dimensions, 7,150 slot-rows):**
  N=1536 K=7168 3-rank; N=37 tail150 2-rank; N=1 K=7; odd N=255 N=1537 N=31;
  N=256/N=129/N=65/N=64; scales include 0 and 255; tail nibbles arbitrary.
  Every record validates deep, all section/odd-N padding is zero, exact
  inverse of all 3 shards restores full linear weight and scale bytes, and
  scratch capacity equals the exact block stride (max 26,112 B at N=1536).
- **Differential (126 cases, 73,866 slot-rows):** independent dense oracle
  reading original native bytes vs A139 `w2.hip` host replay reading mapped
  panels; 4 FP denorm modes (both flush, input-only, output-only, neither),
  3 mask patterns (full, dead, sparse), U=1/2/4 slots, production 75/75/74
  rank splits and synthetic tails/odd N. Signed-zero witness (`N=1,G=24,K=768`
  built from exact E2M1 codes and min-normal activation scales) matches oracle
  in all 4 modes and yields `0x80000000` for mode 2 (`sign_zero` checks).
- **Exception tags (40 checks):** A139 `shape=1` for wrong block dims/grid,
  N<=0/N>1e6, G=0/G=76, K_live invalid (-1,0,256,289,INT_MAX), and full G=224
  through `<75>`; `activity=2` for missing live bit, tail mask bit, tail
  nonzero value, NaN/Inf hidden activation; valid conservative mask passes;
  `scale=4` for weight scale 255 live/dead and dead row1, invalid alpha scales
  (0,-0,-1,1.5,3,NaN,Inf) even on dead groups; valid subnormal alpha power and
  weight scales 0/254 pass; `result=8` for finite overflow; independent
  activity+scale faults produce exact OR `6`; shape returns only `1`.
- **Corruption/inverse (53 checks):** short header, magic, version, hdr/align,
  flags, all reserved fields, rank mismatch, header CRC, bad dims, dims too
  large (including G=0x08000000 pinned before multiply), K_live, all stride
  fields, truncation/append, scale pad, col pad, odd-N high nibble, header FNV
  field rebased with valid CRC, payload flip, valid-code flip. Shallow
  validation accepts a payload flip as the required negative control; deep FNV
  rejects (`body_fnv64`); `unmap_shard` refuses and leaves the destination
  sentinel untouched; a valid-code flip changes kernel result while shallow
  validation still accepts. Invalid map specs reject and clear staging.
- **Kernel mutation controls (5):** zero-filling dead nibbles fails the signed
  zero witness (`got=0 want=2147483648`, mode 0); ignoring slot index fails U=2
  differential (`prod_G75_U2_bit_mismatch`); skipping scale-255 on dead blocks
  fails `tag_scale_255_dead`; permuting the finish reduction tree fails
  differential (`prod_rank_split_m0_p0_bit_mismatch`); flipping a mapper output
  nibble fails exact inverse (`roundtrip_weight_exact_prod_N1536_K7168_R3`).

## 6. Memory accounting (all layers; header-derived, no payload)

Per expert native body is 5,849,088 B; one HMNL v1 block at N=1536 is
`1536 + 32*768 = 26,112 B` (identical to native `1536*17`), so three K-shard
records have body 5,849,088 B plus `3*128 = 384 B` headers = **5,849,472 B**
(+0.0066%). The mapper's retained scratch is one block (26,112 B); output
records are the persistent destination. No extra full native copy is made.

| item | bytes | GiB |
|---|---:|---:|
| per expert native `[1536,3584]+[1536,224]` | 5,849,088 | 0.005 |
| per expert 3-shard HMNL (`75,75,74` + 3 headers) | 5,849,472 | 0.005 |
| per expert single-record conditional (`G=224` + 1 header) | 5,849,216 | 0.005 |
| main 36 MoE layers native routed W2 | 107,810,390,016 | 100.406 |
| main 36 MoE layers 3-shard layout (headers 7,077,888) | 107,817,467,904 | 100.413 |
| main 36 native + layout double peak | 215,627,857,920 | 200.819 |
| MTP layer native / layout | 2,994,733,056 / 2,994,929,664 | 2.789 |
| all 37 routed layers native | 110,805,123,072 | 103.195 |
| all 37 routed layers layout (headers 7,274,496) | 110,812,397,568 | 103.202 |
| all 37 native + layout double peak | 221,617,520,640 | 206.397 |
| double peak + 26,112 B mapper scratch | 221,617,546,752 | 206.397 |
| all 37 layout + one native expert stream + scratch | 110,818,272,768 | 103.207 |
| one layer native + layout peak (512 experts) | 5,989,662,720 | 5.578 |
| dense BF16 W2 (4 layers, header-derived) | 1,015,021,568 | 0.945 |
| shared BF16 W2 (37 layers, header-derived) | 2,987,393,024 | 2.782 |
| routed native + dense/shared W2 context | 114,807,537,664 | 106.923 |
| whole checkpoint tensor bytes (all 77,432 tensors) | 258,257,436,246 | 240.521 |
| whole model with routed W2 replaced by layout | 258,264,710,742 | 240.528 |
| conditional single-record layout (all 37) / header saving | 110,807,547,904 / 4,849,664 B | 103.190 |

Recurring costs charged separately from peak:

- **Map traffic per expert (3 shards):** read native 5,849,088 B + write HMNL
  records 5,849,472 B = **11,698,560 B**; all 37 layers = 221,617,520,640 B.
  Header CRC/FNV is computed in-stream; no second body pass for mapping.
  Per-layer plan/mask production and A139 kernel dispatch costs are outside this
  mapper (not measured; A139 report charges mask production 9,600 B read +
  300 B write per slot plus launch).
- **Validation/inverse traffic per expert:** standalone deep validation reads
  the layout body 5,849,088 B; `unmap_shard` deep-validates then reads the body
  again to rebuild native (11,698,176 B read) and writes 5,849,088 B native
  (17,547,264 B read+write). Batch prevalidation in tests validates every shard
  before any destination write; a failure discards the entire batch.
- **Failure cost:** mapper rejection clears staging/scratch and leaves any
  destination sentinel untouched; a kernel fault costs the full A139 dispatch
  plus status/cleanup and invalidates the batch (no retry/fallback). A late
  scale/activity/result fault cannot be hidden by mapping differences because
  the kernel ORs status and the host must wait/check it (`a139/REPORT.md:17`).
- **Hosted metadata:** 128 B per record is in the table; descriptors/loader
  spans are not payload and are not included; P headers contain no payload
  (`results.txt` header audit, `hm_ml5_loader.cpp:1283`). All numbers are bytes from
  formulas/header audit, not measured device RSS.

## 7. Explicit unknowns, limitations and handoff

- **Not measured / not claimed:** no GPU/HIP build or device parity; no real
  weights/payloads; no activation sparsity or kernel timing; no TTFT, decode,
  cold prefill, whole-step, p99, task-success or session speed; no hardware
  memory residency or L2/HBM traffic; no formal proof or independent review.
  Host floating-point replay is bitwise in the 4 modeled denorm modes, not a
  claim about gfx1151 code generation/FP mode.
- **Unproven input contract:** loader expert split vs K-shard; missing
  group-aligned loader scaling; no cross-rank reduction contract; CuTe scale
  swizzle vs published linear layout; headers-only packet means no real bytes
  can exercise `fetch`; A139 kernel lacks header/CRC/FNV validation; host
  alignment/overlap/device-limit checks remain caller obligations.
- **Conditional options tested (not enabled):** (A) 3-rank K-shard
  `75/75/74` mapper/inverse/per-shard kernel parity passes, but combined
  partials differ from full native fast8 (51/65 rows witness) until reduction
  is defined; (B) single full-K `G=224` record passes mapper/inverse and host
  `<224>` replay, but requires a new explicit instantiation and launch contract,
  and saves only 256 B/expert (4.85 MB over all 37 layers) while full-layer
  layout remains ~100 GiB.
- **Handoff E:** decide the contract before any production change: either
  (1) extend the loader/runtime to emit verified group-aligned K-shard spans
  (weight 16 B/group, scale 1 B/group) with defined ownership and a native
  cross-rank reduction specification, or (2) authorize a reviewed single-record
  HMNL v1 `G_MAX=224` contract with new explicit instantiation and host
  alignment/device checks. Then cross-build unchanged mapper/validator plus
  `w2.hip` on the build machine, run exact device differential for all slots,
  ranks, tags, scales/padding, and only after independent paired review and
  separate authorization run matched dense vs candidate full-work measurements.
  Reject on any bit mismatch, missing tag, padding/CRC/FNV failure, or
  unmeasured/unexplained cost. Fallback is always the unchanged native path;
  no silent K-shard or G_MAX fallback is permitted.
