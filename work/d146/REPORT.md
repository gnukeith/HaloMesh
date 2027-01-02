# D5 W2 layout study report (work/d146)

## Result

D5 is implemented as a single-copy, reversible, blocked/interleaved W2 payload for both native routed MXFP4 experts and BF16 dense/shared trunk weights. It switches between sparse neuron selection and dense block traversal over the same bytes, with no second weight copy. The CPU prototype passes all 9,761 checks with zero failures: byte inverse is exact (including odd/even tails and production MX geometry), sparse/dense outputs are bit-identical to the canonical strict-FP reference, metadata corruption is rejected, and the negative controls fail as intended.

D5's measured (model) trade is narrow and honest. On aligned production MXFP4 masks it matches NM32/64/128 on 32-byte sector bytes, beats NM32 and NM64 on coalesced request counts for clustered, nearly-dense, and dense masks, ties NM128 on dense requests, and keeps the small 64-row state footprint of NM32 while NM128 needs a 256-row tile. On isolated irregular sparse masks, exact-tail NM128 still has fewer requests (lower bytes are equal), and D5's dense switch only breaks even at full-group density; the near-dense threshold 28 trades extra bytes for fewer requests. On all-tail shapes (for example MX N=63, K=96), D5's compact tail can touch more sectors than a padded aligned NM32 layout. No hardware speed claim is made.

## Inputs, pin, and scope

- Source-only pin: `neurons/manifest.sha256` SHA-256
  `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
- Read only assigned source inputs: cycle briefs (`compare-v1/brief.md`, parent `brief.md`, `frontier.md`, `review policy`, `events.md`, `neurons/brief.md`), neuron root `*.txt` and `params.json`, `manifest.sha256`, and `src/` specs/kernels/tests for `relu2_w2_v4`, `relu2_w2_v3`, `relu2_w2`, `bf16_relu2_w2_v2`, `bf16_relu2_w2`, `w1_relu2_fused*`, `w2_bm64_v2b`. Not read: `prior/`, `runs/`, real payloads, other agents' work.
- Source pin was rechecked by hashing `manifest.sha256`; manifest entries verified with `sha256sum -c`.
- All weights, masks, and activations are deterministic synthetic data. No checkpoint, no real prompt, no hardware, no network, no services, no checkout source edits.
- Strong references from pinned source: canonical MXFP4 `weight_from_panel` and strict `fmaf` g-ascending chain plus tree 16,8,4,2,1 (`relu2_w2_v4_spec.hpp`); BF16 Split-K strict FMA and balanced split tree (`bf16_relu2_w2_v2_spec.hpp`); 32/64/128-byte neuron-major controls implemented with the same mask builder and arithmetic semantics.

## D5 design summary

### D5-MXFP4 (routed experts)
- Geometry: `N` output rows, `K` neurons, `G=K/32`; payload is a pure permutation of `N*G*17` canonical bytes (nibble bytes `N*K/2` plus E8M0 scale bytes `N*G`).
- Full stripe `R=64`: tile `(stripe s, group g)` is 1088 B = 64 scale bytes (`[0,64)`) plus 32 neuron sectors of 32 B (`[64+32j,+32)`), row `2b` low nibble and row `2b+1` high nibble. Tiles are stripe-major, so dense traversal is linear and sparse access reads shared scale sectors once plus only active neuron sectors.
- Even tail `T_e=(N%64)&~1`: per group, `T_e` scale bytes then 32 chunks of `T_e/2`; odd final row: canonical `[16G nibbles][G scales]`. Total payload stays exactly `N*G*17`, with no payload padding.
- Static metadata: 64-B header (magic, version, format, N, K, G, stripe, flags, F, tail, payload/meta sizes, force count), `force_masks[G]` uint32, and `all_scales_normal` byte. Production `G=224` gives 961 B stored metadata (64 + 896 + 1), versus the pinned v4 reference's 8065 B (`force` 4G + `safe_min_exp` 32G + flag) plus per-entry lists.
- Runtime masks: for T=1..8 tokens, builder reads `mid[T*K]` and `force_masks[G]`, writes `T*G` uint32 masks. `active = force_bit || bits(x) != 0x00000000`; only exact `+0.0f` is skippable. Negative zero, subnormal, NaN, and Inf remain active. Group union/popcount replaces per-neuron group lists, counts, and order arrays.
- Mode switch: sparse group reads only its 64-B scales plus active 32-B neuron sectors; dense group reads the full 1088-B tile and computes all 32 neurons in canonical order. Default strict threshold is 32 (dense only when all 32 neurons are active), where sparse and dense sector counts tie; threshold 28 is tested as a bytes-for-requests trade.

### D5-BF16 (dense/shared trunk)
- Full stripe `R=16`, block `B=32`; 1024-B tile holds 32 neuron chunks of 16 BF16 values (32 B each), stored `(stripe, block)` contiguous; last block is compact for `K%32`; tail rows `N%16` follow as canonical rowwise BF16. Total bytes `N*K*2`, no padding.
- Header plus `force_bits[ceil(K/32)]` uint32; production `K=7552` (`W=236`) gives 1008 B stored metadata. Same compact token-mask builder; dense block switch at `B` full active, optional threshold.
- Arithmetic contract: Split-K `S in {1,2,4,8}` with contiguous k ranges, strict FMA ascending k from `+0.0f`, partials reduced by fixed balanced tree `((p0+p1)+(p2+p3))` recursively. Weight sectors are independent of S; partial write/read traffic, launches, and sync grow with S>1.

## Exactness and metadata verification

- Weight decoder: all 4096 `(nibble, scale)` pairs pass; fast bits equal slow bits for all scales 1..252; scale 0/253/254/255 behavior and error flags match; scale 1, nibble 1 yields exact subnormal `0x00400000`.
- Byte inverse: 16 MX shapes including `N=1536, K=7168` production geometry (5,849,088 B payload, 961 B metadata), all tails/odd rows and repack byte-equality; 12 BF16 tail/odd shapes with byte equality. Pack mutations (swapped nibble halves, rotated scales, dropped odd row, BF row swap) all make unpack differ.
- Metadata: 15 header-field corruptions per format rejected; capacity, alignment, null, shape, split, threshold, and semantic `force`/`all_scales_normal` errors all rejected. Rejected metadata reads 0 weight bytes and issues 0 launches (64-B header probe only).
- Arithmetic parity: MX 8 cases with T=1,2,4,8, tails/odd rows, normal and special scales/weights, thresholds 33,32,28,1, all bit-equal to canonical (errors equal too). BF16 7 cases with T=1,2,4,8 and S=1,2,4,8, tails/odd blocks, special weights, all bit-equal. Host NaN propagation uses the deterministic pinned-v2 policy (quiet first NaN operand, else canonical qNaN), so host parity is compiler-independent.
- Replay guard proof: for finite skipped weight and `x=+0`, one dense term `FMA(w,+0,acc)` can only leave `acc` unchanged or change `-0` to `+0` (NaN payload can change only if `acc` is already NaN). It cannot change `+0` to `-0`. Therefore dense state is never more negative than sparse; if sparse final is not `-0` or NaN, dense matches bit-for-bit. Sparse final `-0` or NaN triggers a dense stripe/split replay. Non-finite weights are force-active, so skipped terms are always finite.
- Negative controls (all observed):
  - MX signed-zero replay triggers: `replay_stripes=1`, `replay_bytes=2176`, `replay_sectors=68`; disabling replay causes 64 output bit diffs.
  - MX force-mask control: canonical error `0xa`, ignore-force error `0x0`, 1 output bit diff.
  - MX tree control: fixed tree `0x3f800000` (1.0) vs sequential `0x00000000`, 1 bit diff.
  - BF16 signed-zero replay: `replay_stripes=1`, `replay_bytes=128`, `replay_sectors=4`; disabled replay differs.
  - BF16 force control differs when force ignored; BF16 split tree `0x3f800000` vs sequential `0x00000000`, 1 bit diff.
- Syntax/compiler checks: strict flags `-O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`, no FP64 in arithmetic. HIP source is unbuilt and unverified (see below).

## Traffic and metadata results (L2 analytic model)

Model: 32-B sectors, coalesced contiguous requests up to 128 B within stripe/split units, strict exact byte-range ranges, no cross-expert sharing, weight read once per active union neuron per call. `meta` is recurring per-call metadata traffic (mask build read/write plus compute mask/flag reads); `stored` is static metadata. Activation/output/partial bytes are tracked separately in `results.txt`; partial traffic for BF16 S>1 is charged. Directly dense mode skips mask build.

### MXFP4 production N=1536, K=7168, T=1, payload 5,849,088 B, stored meta 961 B

| Mask | Layout | Sectors (B) | Requests | State/tile (B) | Notes |
|---|---|---:|---:|---:|---|
| irregular p=.25 | D5 strict | 1,745,664 | 35,832 | 8,192 | useful=sectors; dense 0% |
| | NM32 | 1,745,664 | 49,176 | 8,192 | |
| | NM64 | 1,745,664 | 24,588 | 16,384 | |
| | NM128 | 1,745,664 | 13,638 | 32,768 | fewer requests, 4x state |
| clustered p=.25 | D5 strict | 1,720,320 | 15,816 | 8,192 | coalesces active runs |
| | NM32 / 64 / 128 | 1,720,320 | 48,384 / 24,192 / 13,440 | 8,192 / 16,384 / 32,768 | |
| nearly dense p=.95 | D5 strict | 5,584,128 | 46,800 | 8,192 | 21% groups dense-switch |
| | D5 threshold 28 | 5,836,032 | 45,744 | 8,192 | 99% dense switch, +4.5% sectors |
| | NM32 / 64 / 128 | 5,584,128 | 169,128 / 84,564 / 43,626 | 8,192 / 16,384 / 32,768 | |
| dense p=1 | D5 strict | 5,849,088 | 45,696 | 8,192 | 100% dense switch |
| | NM32 / 64 / 128 | 5,849,088 | 177,408 / 88,704 / 45,696 | 8,192 / 16,384 / 32,768 | D5 ties NM128 requests at 1/4 state |
| dense forced | D5 / NM128 | 5,849,088 | 45,696 | 8,192 / 32,768 | recurring meta 1 B vs 31,361 B mask-driven |

- Recurring meta MX T=1/2/4/8: 31,361 / 61,825 / 122,753 / 244,609 B (includes mask build read+write and compute mask reads). Stored metadata is 961 B per expert.
- Token scaling (T=1,2,4,8): irregular p=.25 has union .24/.43/.68/.90 and per-token weight sectors 1,678,848 / 1,366,272 / 1,017,792 / 663,072; shared p=.25 rho=.80 has union .25/.29/.33/.38 and per-token weights 1,714,944 / 978,432 / 546,816 / 305,760; clustered p=.25 rho=1 has union .25 for all T and per-token weights 1,720,320 / 860,160 / 430,080 / 215,040. Weight sectors are identical across D5 and NM32/64/128 on aligned production shapes; only requests and state differ.
- Batched sessions S=1,2,4,8 with shared T=4 mask: per-session weight sectors 2,196,480 / 1,098,240 / 549,120 / 274,560; per-session total weight+meta 2,319,233 / 1,220,993 / 671,873 / 397,313. Separate cold calls stay at 2,319,233 per session. This assumes co-scheduled batched sessions; L2 reuse across calls is unknown and not claimed.
- Expert overlap E=1,4,10 (same shared mask): total weight sectors 2,194,176 / 8,776,704 / 21,941,760; per-token weights 548,544 / 2,194,176 / 5,485,440; total meta 122,753 / 491,012 / 1,227,530. Linear; no cross-expert weight sharing is assumed.

### BF16 production N=5632, K=7552, T=1, payload 85,065,728 B, stored meta 1008 B

| Mask | Layout | Sectors (B) | Requests | State/tile (B) |
|---|---|---:|---:|---:|
| irregular p=.25 | D5 strict | 21,446,656 | 514,976 | 64 |
| | NM32 / 64 / 128 | 21,446,656 | 670,208 / 335,104 / 167,552 | 64 / 128 / 256 |
| clustered p=.25 | D5 strict | 21,266,432 | 177,408 | 64 |
| | NM32 / 64 / 128 | 21,266,432 | 664,576 / 332,288 / 166,144 | 64 / 128 / 256 |
| nearly dense p=.95 | D5 strict | 80,638,976 | 680,416 | 64 |
| | D5 threshold 28 | 84,660,224 | 666,688 | 64 |
| | NM32 / 64 / 128 | 80,638,976 | 2,519,968 / 1,259,984 / 629,992 | 64 / 128 / 256 |
| dense p=1 | D5 strict | 85,065,728 | 664,576 | 64 |
| | NM32 / 64 / 128 | 85,065,728 | 2,658,304 / 1,329,152 / 664,576 | 64 / 128 / 256 |
| dense forced | D5 / NM128 | 85,065,728 | 664,576 | 64 / 256 |

- BF recurring meta T=1 is 33,040 B (T=4: 129,328 B); D5 mask-driven launches=2, sync=1; forced dense launches=1, sync=0.
- BF Split-K T=4 irregular p=.25: weight sectors stay 57,604,096 for D5 and NM128 across S=1,2,4,8. D5 requests 735,328 / 735,328 / 736,032 / 736,384 vs NM128 450,032 constant. Partial write+read bytes 0 / 360,448 / 720,896 / 1,441,792; launches 2/3/3/3; sync 1/2/2/2.

### Tails, odd rows, and negative findings

| Shape | Layout | Payload storage (B) | Sectors (B) | Requests | State/tile (B) |
|---|---|---:|---:|---:|---:|
| MX N=2369,K=224 | D5 strict | 281,911 | 72,352 | 1,619 | 8,192 |
| | NM128 exact/pad | 281,911 / 303,415 | 72,352 | 637 | 32,768 |
| MX N=63,K=96 | D5 strict | 3,213 | 1,664 | 33 | 8,192 |
| | NM32 exact | 3,213 | 1,600 | 36 | 8,192 |
| | NM32 pad | 3,309 | 1,024 | 42 | 8,192 |
| | NM128 pad | 12,525 | 1,024 | 42 | 32,768 |
| MX N=130,K=64 | D5 strict | 4,420 | 1,408 | 45 | 8,192 |
| | NM32 exact / pad | 4,420 / 6,404 | 1,824 / 1,920 | 57 / 57 | 8,192 |
| | NM128 exact / pad | 4,420 / 8,452 | 1,824 / 1,920 | 19 / 20 | 32,768 |
| BF N=5633,K=77 | D5 strict | 867,482 | 202,912 | 4,589 | 64 |
| | NM32 exact / pad | 867,482 / 869,792 | 203,168 / 203,328 | 6,354 / 6,354 | 64 |
| | NM128 exact / pad | 867,482 / 877,184 | 203,168 / 203,328 | 1,602 / 1,602 | 256 |

- D5 does not dominate NM128 on isolated sparse request counts: MX irregular p=.25 is 35,832 vs 13,638; BF irregular p=.25 is 514,976 vs 167,552. NM128 gets this by a 256-row/64-row tile; its state is 4x D5. D5 wins request counts over NM32 and NM64 on clustered/nearly-dense/dense masks and ties NM128 on dense.
- Threshold 28 reduces requests about 2% on nearly dense MX/BF while adding about 4.5% to 5% sector bytes; default threshold 32 never adds bytes for groups below full density and switches only complete groups.
- Tail soft spot: for all-tail MX N=63,K=96, D5 sectors (1,664) are worse than padded NM32 (1,024) because compact unaligned tail chunks span two sectors; padded storage is 3,309 B vs D5 3,213 B. On MX N=130,K=64 D5 sectors (1,408) beat both exact and padded NM at all C. On MX N=2369,K=224 D5 ties sectors but has more requests than NM64/128. Any production adoption needs a shape-dependent tail decision or sector-aligned tail variant; D5 is not a universal tail win.
- D5 adds no payload padding; padded NM rows above are baseline models only. Packing peak: prototype holds canonical source plus D5 destination plus metadata (2x payload transient); steady state is one payload copy. Switching sparse/dense never copies weights. Full BF production payload was modeled as traffic formula, not packed in the test, to keep host RSS bounded; MX production payload was packed, inverted, and metadata-validated.

## Evidence level, unknowns, and next step

- Evidence: L1 math for the replay invariant and tree/split order; L2 analytic traffic simulation; L3 host CPU prototype with bit-exact parity and byte inverse. There is no L4/L5/L6 hardware result, no GPU build, no real weights, and no end-to-end runtime or per-session speed measurement.
- Unknowns: real activation mask distributions, cache/L2 reuse across calls and sessions, device NaN payload behavior, actual gfx1151 request/sector efficiency, replay frequency on native weights, and HIP compilation/performance. No additive overlap or model speed claims are made.
- Total-improvement condition: D5 only earns adoption if hardware elapsed matched work beats NM128/NM64 on the actual mask mix and dense path while preserving exact parity and state budget; if hardware sparse requests are dominated by NM128's wider loads, retain NM128 or use a shape-dependent tail fallback. The falsifiable next protocol is a dev-host cross-build (never on compute nodes) of the minimal HIP access/probe source plus a full wave32 kernel, cold-L2 A/B against NM32/64/128 and canonical dense, counters for sectors/requests, bit parity against the CPU oracle, then the mandatory pre-deploy review gate.
- Next named consumer: coordinator E/ME10.

## Reproduce, files, checksums

Run from `work/d146`, under the assigned exclusive cycle lock and core:

```
CYCLE=<cycle-root>
ulimit -c 0 -f 16384
PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/.tmp" \
  flock -x "$CYCLE/limits/4" taskset -c 4 ./run.sh > results.txt
```

- `run.sh` compiles with `g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`, runs the prototype, removes only its own `.tmp` binary/directory, and uses strict IEEE flags. Final observed run: exit 0, 5.46 s, max RSS 223,512 KiB, scratch clean, `SUMMARY checks=9761 failures=0`.
- Files: `PLAN.md`, `d5_layout.hpp`, `d5_w2.cpp`, `d5_w2_gfx1151.hip` (unbuilt minimal access/probe sketch, not a qualified kernel), `run.sh`, `results.txt`, `REPORT.md`, `CHECKSUMS.sha256`.
- Checksums: verify from `work/d146` with `sha256sum -c CHECKSUMS.sha256`. Assigned input pin remains `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
- No checkout source files were edited; no binaries, temp directories, services, branches, or commits were left behind. Cleanup removed `.tmp`, test binary, and diagnostic time file; only the listed deliverables remain.

## Red-flag scans and integrity notes

- `integrity` `ml_redflag_scan.py --files ...`: 4 CHECK hits, 0 HIGH. All are deterministic synthetic seed assignments (`Rng` default and fixed table seeds `0x1000`, `0x2000`, `0x4000`, plus per-case seeds `1000+`, `2000+`, `7000+`, `8000+`, `0x6000+`, `0x8000`). All configured seeds ran every time; no best-seed selection. False positive/justified.
- `performance` `perf_redflag_scan.py --files ...`: 1 HIGH (`DEBUG_BUILD` on `-fno-fast-math`) and 40 CHECK logging hits. The HIGH is justified: `-fno-fast-math -ffp-contract=off` is required for the strict IEEE contract and byte/bit parity, and `-O2` stays optimized; this is a CPU prototype, not a benchmarked release build. The logging hits are the test/report CLI's intentional `printf` output, not a hot path or kernel; the unbuilt HIP file has no logging. False positive/justified.
- Deviations from the request: no GPU build or hardware run (explicitly forbidden); no real payload or full checkpoint; BF production payload not packed in host tests because traffic is analytic and full host packing is unnecessary; HIP source is unbuilt. No tests were skipped or weakened.
