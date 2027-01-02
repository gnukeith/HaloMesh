# D5 W2 layout study - plan (work/d146)

## Scope and pinned inputs
- Assignment: E neuron D5 independent design; own `work/d146` only; core 4.
- Source-only pin: `neurons/manifest.sha256` SHA-256
  `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
  Read only root `*.txt`, `params.json`, `src/{relu2_w2,relu2_w2_v2,relu2_w2_v3,relu2_w2_v4,bf16_relu2_w2,bf16_relu2_w2_v2,w1_relu2_fused*,w2_bm64_v2b}` and the manifest. Not read: `prior/`, `runs/`, real payloads, other agents' work.
- No checkout source edits; all new artifacts are under `work/d146/`. No network, hardware, services, installs, commits, or delegation.

## Current path and cost (from pinned source)
- Native routed MXFP4 W2 per expert/rank: `N=1536` output rows, `K=7168` neurons (TP3 neuron shards 2400/2400/2368; `G=K/32` groups). Payload = `N*G*17` bytes = `5,849,088 B` for the full cluster expert (`N*K/2` nibble bytes + `N*G` E8M0 scale bytes). GGML split-half nibbles are packed along K within each `(n,g)` 16-byte block; scales are per `(n,g)` uint8.
- Native BF16 dense/shared trunk W2: `N=5632` output rows, `K=7552` dense or `K=2432/2432/2304` shared per TP3 rank => `N*K*2` bytes (exact transpose of rowwise BF16, byte-for-byte lossless).
- Existing qualified 64-byte neuron-major MXFP4 reference (`relu2_w2_v4_spec.hpp`): 128-row tiles, 32 neuron x 64-byte chunks, separate scale array, per-expert `force_masks[G]` (4G B) + `safe_min_exp[G*32]` (32G B) + flag, plus per-entry mask/list metadata (`counts[32]`, `glists[32*G]`, `order[16]`). Its sparse path is sector-selective only at 64 B. Existing 32-byte (`relu2_w2_v3`) and 128-byte variants are the competing chunk widths; a pure column-major chunk layout is cheap sparsely but row-tiled dense access loses cross-neuron coalescing unless the accumulator tile grows with C.

## D5 design: single-copy Dual-Mode Block-Interleaved W2
Notation: sector = 32 B (hardware transaction unit used by the model); full stripe and block sizes chosen so every sector boundary is explicit. D5 stores one byte-exact permutation of native payload plus compact metadata. No second weight copy exists in steady state; switching mode is a per-group/per-call decision over the same bytes.

### D5-MXFP4
- Full stripe: `R=64` output rows. Neuron block: one MXFP4 group `B=32`. Tile `(stripe s, group g)` = 1088 B:
  - bytes `[0,64)`: 64 scale bytes for rows `64s..64s+63`, one byte per row (`R` scale bytes);
  - bytes `[64 + 32*j, 64 + 32*(j+1))`: neuron `j`'s 32-byte nibble sector; byte `b` packs row `2b` (low nibble) and row `2b+1` (high nibble).
  - Offsets are 32-B aligned; scales and nibble sectors share the same tile so dense access is one contiguous stream and sparse scale sectors are shared by all active neurons of the group.
- Tiles are stored stripe-major, group-major inside stripe: `(s,g)` order is contiguous and matches dense reduction order (all groups for one row stripe), so dense reads are linear.
- Tails (exact inverse, no payload padding): `F=N/64` full stripes. If `T=N%64 >= 2`, the even tail `T_e=T&~1` is stored as one compact partial stripe per group: `T_e` scale bytes plus `32` nibble chunks of `T_e/2` bytes (`17*T_e*G` bytes total). If `N` is odd, the final row is stored in a canonical row-major tail region `[G*16 nibble bytes][G scale bytes]` (`17G` bytes). Payload bytes always equal `N*G*17`; inverse is exact for every byte/nibble/scale, including tail alignment and nibble 8/15.
- Stored metadata: fixed header (magic, version, format, N, K, G, `R`, F, T, payload size, offsets/sizes, odd-tail flag), `force_masks[G]` uint32 (bit j if any row weight of neuron `32g+j` is non-finite under `weight_from_panel`), `all_scales_normal` 1 byte. No `safe_min_exp` array: D5 uses a sparse replay guard instead.
- Runtime masks: for T tokens (`T=1..8`), builder reads `mid[T*K]` and `force_masks[G]`, writes `masks[T][G]` uint32 (`active_t = force_bit || bits(mid[t,k]) != 0x00000000`). A neuron is skipped only when `x` is exactly `+0.0f` (bits 0) for that token and force bit is clear. Negative zero, NaN, Inf, subnormals are active. Union mask/count per group is derived from the T masks by OR/popcount; no per-neuron group lists, counts, or sorting order are stored.
- Access modes over the same tiled bytes:
  - sparse: for each active group/stripe read the 64-B scale region once plus only active neurons' 32-B sectors; iterate active neurons in fixed j order to preserve logical order; coalesce adjacent active sectors up to 128 B.
  - dense per group: when union active count reaches threshold (default strict `k==32`; configurable near-dense threshold tested separately) or caller forces dense, read the full 1088-B tile and compute all 32 neurons with actual x in canonical order. For `k==32` sectors tie sparse and dense, so dense switch removes mask-guided control without extra bytes; for `k<32` dense reads extra sectors and is only a control-overhead tradeoff.
  - tail rows use the compact tail region; sparse tail reads scale bytes and active neuron chunks at their unaligned ranges, dense tail reads the region linearly; sector/request model accounts for alignment overfetch.
- Exactness guard (MXFP4): active terms run strict `fmaf` in g-ascending order per lane j then the fixed tree 16,8,4,2,1 (no FP64, no fast-math). Sparse skips only finite-weight terms with `x=+0`. If a sparse result is `-0.0f` or NaN for a row/token, D5 replays that row/stripe densely from the same layout and overwrites the output; replay bytes are charged. Non-finite weights are forced active for all tokens. This replaces the 32G-byte `safe_min_exp` metadata with a rare dense replay on signed-zero/NaN corners; proof and counterexample mutants are in the tests.

### D5-BF16
- Full stripe `R=16` output rows; neuron block `B=32`; tile = `32 * 32 B = 1024 B`, each neuron chunk is 16 native BF16 values (32 B, one sector) for those rows. Tiles stored `(stripe, block)` contiguous; last block may have `K%32` neurons (compact, exact bytes). Tail rows `N%16` stay canonical rowwise BF16 after the blocked prefix (exact total `N*K*2` bytes). Dense reads contiguous; sparse reads only active neurons' 32-B chunks; tail sparse reads canonical elements with modeled sector amplification.
- Stored metadata: header + `force_bits[ceil(K/32)]` uint32 (non-finite BF16 column bit). Runtime masks `masks[T][ceil(K/32)]` built from `mid` and force bits using `+0` skip rule. No scales.
- Arithmetic: Split-K `S in {1,2,4,8}`: each split accumulates its contiguous k range in ascending k from `+0.0f` using strict FMA on widened BF16; partials reduced in the fixed balanced binary tree. Dense and sparse paths preserve this order; sparse runs active neurons ascending per split and replays a split/stripe densely if any sparse partial is `-0.0f` or NaN. Sparse weight bytes are read once per active neuron union across T tokens; partial traffic = `S*T*N*4` bytes and reduction reads `S*T*N*4`/writes `T*N*4` when `S>1`.
- S=1,2,4,8 tested with shared/irregular masks; layout is independent of S so no weight copy changes. Production geometry and tail shapes tested with bounded synthetic data.

## Strong controls and traffic model
- Canonical dense reference: row-major native payload, no layout transform, exact native weight decode, same strict arithmetic order; output-bit oracle.
- Neuron-major controls `NM_C`, `C in {32,64,128}` bytes per neuron chunk:
  - full-column neuron-major with chunks of C bytes covering `2C` MXFP4 rows (`C/2` BF16 rows), scales separate group-major for MXFP4; exact-tail variant (pure permutation, no padding) and aligned/padded variant (each neuron column rounded to C) both modeled.
  - same compact bitmask builder and same mask semantics as D5 to avoid a metadata strawman.
  - natural row tile `R_C=2C` (MXFP4) / `C/2` (BF16) and a fixed 64-row-tile variant; report accumulator/LDS state footprint and request coalescing. Long chunks reduce sparse request count only by enlarging the row tile/accumulator working set and/or incurring tail padding.
- Traffic accounting (L2 analytic model, exact byte ranges): unique 32-B sectors of weight payload touched, contiguous load requests after coalescing up to 128 B, stored metadata bytes, mask-builder reads/writes, input/output/partial bytes, replay bytes, launches/fences, and peak buffers. Weight bytes count once per active union neuron per expert call; shared T-token masks amortize weight reads across active tokens; S sessions batched with identical masks reuse the same weight read (separate cold calls multiply; L2 reuse across calls is marked unknown). Expert overlap sums unique expert reads; no cross-expert sharing assumed.
- Synthetic mask families: irregular i.i.d. Bernoulli, clustered runs, nearly dense (`p=0.90/0.95/0.99`), and shared masks (shared active core `rho` across T=1,2,4,8 plus independent per-token activity). Production geometries plus tail shapes (`N`/`K` not divisible by stripe/block/chunk) are included. Deterministic seeds; report per-mask family and T/S; no real weights or prompts.

## Counterargument, disproof, and limits
- Counterargument: NM128 exact-tail may tie D5 sector bytes and beat D5 request count on isolated sparse masks if the kernel can afford its 256-row accumulator footprint; D5's claimed advantage is the joint bound on row-tile state and request/coalescing efficiency, plus exact tails and compact metadata/replay control. If D5 does not beat NM128 in any traffic/state regime, record the negative result and retain NM64/NM128 as stronger controls.
- Minimal disproof: find any mask/tail where D5 inverse differs by ≥1 byte, any arithmetic case where sparse/dense differ by ≥1 output bit (including -0/NaN/Inf/subnormal/E8M0 0/253/254/255), or any traffic row where D5 has > NM_C sectors/requests without lower state/overhead; preserve the counterexample.
- Conditions for total improvement: D5 must only replace NM_C if its block-switch and exact-tail savings outweigh large-chunk sparse request efficiency and its replay/mask-build overhead; no end-to-end speed claim is valid without L4+ hardware measurement.
- Limits: no GPU build, no hardware timing, no full checkpoint, no real payload. CPU prototype gives L2/L3 evidence for byte inverse, arithmetic parity, metadata, and traffic/model claims only. Next named consumer: coordinator E/ME10; next hardware step is a matched sparse/dense benchmark using the same masks and measured sectors/requests, not a speed claim here.

## Verification/negative controls
- Byte inverse: exhaustive permutation/coverage checks on small shapes, all tail residues, production MXFP4 expert roundtrip, all 4096 (scale,nibble) decodes; mutate nibble/scale/tail placement and require detected diffs.
- Logical order: canonical oracle bit-compares dense/sparse/replay paths for MXFP4 G=1..5 unroll tails and BF16 S=1,2,4,8; mutate g order, tree order, split tree and require nonzero diffs.
- Metadata/dimensions: validate magic/version/shape/offsets/alignment/payload size, force bits, all_scales_normal; corrupt each and require rejection; verify padded vs exact-tail byte counts.
- Exceptional cases: +0, -0, subnormal, Inf, NaN, E8M0 scales 0/253/254/255, overflow, force-bit negative control, replay-triggering negative zero; verify bit parity and charged replay bytes.
- Process limits: compile/run via `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, output-local TMPDIR, one core 4 lock/job; keep RSS <650 MiB and scratch <64 MiB; clean binaries/temps before handoff; record checksums and reproducible `run.sh`.
