# D186 REPORT - whole-expert D169 producer under the official E4M3 contract

## Decision and scope

Completed the producer-side rework in `work/d186` only:

- The D169 bridge now targets one actual whole routed expert per resident
  record: W2 rows `N=1536`, W2 K columns `7168 = 224` MXFP4 groups, W1 rows
  `7168`, W1 input `1536`, HMNL record `5,849,216 B`, rank residency
  `171/171/170`. The old `75/75/74` rank K-shard shapes are rejected by the
  production constructor and by default validation.
- Raw W1 mid is **not** a valid input to W2 under the official routed
  `MXFP4 x MXFP8` activation contract. The official path applies routed clamped
  relu2 with a BF16 rounding point before the square and a BF16 square output,
  then quantizes each 32-element group to E4M3 values with a per-group E8M0
  scale. The old D169 bridge passed research F32 relu2 mid with a constant
  float `asc=1.0`, which changes W2 output bits on host counterexamples (below).
- Implemented one fused producer pass that computes the official activation,
  the per-group E4M3 codes and E8M0 scales, decoded E4M3 act values, and the
  active mask from the E4M3 code **after** the quantization rounding point.
  There is no second tensor pass and no separate mask builder.
- Kept activation scales typed (`struct E8M0Scale`, one byte, code 0..254) and
  kept slot identity explicit (resident record id + route z + epoch, with an
  inactive sentinel and cleared skipped-slot rows).
- Tested host positives, old-input counterexamples, stale records, tails,
  dense versus zero-skip ordered arithmetic, guards, negative controls, and an
  independent E4M3/quantizer oracle. Producer only: loader mapping and the
  production W2 consumer are other owners. No weight precision or weight bytes
  were changed.

## Inputs, pin and limits

- Read-only inputs: `Q/e224` (whole-expert source, patches, `panels.log`,
  `panels.sh`, `test_d169.cpp`, `d169_bridge.hpp`, `d169_hip.hpp`, `w2.hip`,
  `dense.hip`, `d5.hip`, `reference.hip`, `d175_*`, `d168_mapper.hpp`),
  `Q/d147`, `Q/d168`, `Q/me10`, `Q/d167` (reports/plans and
  `me10_w2.hpp`, `me10_main.cpp`, `d168_mapper.hpp`), plus the shared wave,
  cycle and neuron briefs.
- `Q/e224/manifest.sha256` verified 16/16 entries with `sha256sum -c`.
  `inputs.sha256` pins the 27 assigned input files actually read.
- CPU only, one core (core 4), one job, `flock -x <cycle>/limits/4`,
  `taskset -c 4`, `ulimit -c 0 -f 16384` when invoked via `bash run.sh`,
  `TMPDIR=work/d186`, `PYTHONDONTWRITEBYTECODE=1`, max RSS measured
  `21,752 kB`, elapsed `0.09 s` for the main host binary. No HIP, Rust/Cargo,
  network, service, hardware, real weights, payloads, or commits.

## Source facts used

- Old D169 contract (`Q/e224/d169_bridge.hpp:15-20,267-338`): `kMaxG=75`,
  `kFlashRankNw1={2400,2400,2368}`, `kFlashRankG={75,75,74}`, `asc` initialized
  to float `1.0`, F32 mid shared with A139 W2. `Q/e224/test_d169.cpp` shows
  the old rank-shard record sizes `1,958,528` and `1,932,416 B`.
- Whole-expert evidence (`Q/e224/panels.log`, `Q/e224/panels.sh`, `w2.hip`,
  `dense.hip`, `d5.hip`): strict gfx1151 cross-build diagnostics for the
  `<224>` instantiation, wave32, denorm mode 3, zero spills, zero scratch;
  `Q/e224/w2.hip` accepts `G<=G_MAX` and records one HMNL v1 slot.
- Official routed activation and quantization (`Q/me10/me10_main.cpp:288-294`,
  `Q/me10/me10_w2.hpp:53-117`, `Q/d147/REPORT.md`):
  `act_routed` = F32 tanh, BF16 rounding of the clamp, relu with NaN
  propagation, BF16 square; `_rms_norm_store` quantize branch = peak over used
  BF16 values, E8M0 code from `peak*(1/448)`, E4M3 nearest-even encode, decoded
  E4M3 value consumed by W2. `Q/d168/REPORT.md` gives published geometry,
  loader whole-expert split `171/171/170`, and the mismatch of `75/75/74`
  shards (different `g%8` wave phases, synthetic combine bit differences).
- Denorm/signed-zero rule (`Q/d167/REPORT.md`): with encoded E4M3 code values
  (`x >= 2^-9`) and `asc`, the A139 `preserve_zero` threshold is statically
  false. Skipping E4M3 zero lanes is exact for the ordered consumer.

## What was built

| File | Role |
|---|---|
| `d169_bridge.hpp` | CPU-testable producer and bridge body: typed `E4M3`/`E8M0Scale`, E4M3 RNE codec, routed BF16 activation, MXFP8 group quantizer and post-rounding mask, whole-expert `Shape`/`RouteTable`/`ResidentMap`/`Plan`, single-pass `produce_bridge`, `validate_bridge`/`verify_bridge_outputs`, load-time `force_from_hmnl*`, slot ring state machine. |
| `d186_producer.hip` | Optional HIP source for coordinator cross-build, not built here: one launch, wave per `(route z, group g)`, official activation + peak warp reduce + E4M3/E8M0 + ballot active mask in one active tensor pass, skipped-slot clear and slot rec/epoch tasks. Whole expert only, wave32 strict FP, no weight changes. |
| `d186_test.cpp` | Host executable with independent E4M3 table oracle, ordered A139 dense and zero-skip consumer references, all 4 denorm modes, old-input/positive controls, stale records, tails, guards, mutants and error/ring tests. |
| `run.sh` | Reproduces g++ `-O2`, clang++ `-O2`, and clang++ ASan+UBSan strict host builds/runs under the core 4 lock; removes binaries. |
| `results.txt`, `results_clang.txt`, `results_san.txt`, `time.txt` | Observed run outputs and resource record. |
| `inputs.sha256`, `manifest.sha256` | Assigned input hashes and deliverable hashes. |

### Producer contract in `d169_bridge.hpp`

- Input `raw` is F32 W1 accumulator (pre routed activation), `[S][Nw1]`.
  Output `act` is decoded E4M3 F32 values `[S][Nw1]`, the actual A139 W2
  activation input; `scale` is typed `E8M0Scale[S][G]`; `active`, `force`,
  `union_mask` are `[U][G]` words; `rec` and `slot_epoch` are `[S]` slot
  identity words. `act` may alias `raw` exactly for in-place fusion; any other
  overlap is rejected.
- For each active `(route z, group g)`, all `C<=4` slots of z are processed in
  one group pass. Each used lane is read once, activated, peak-reduced, scaled
  and E4M3 encoded/decoded, then written once as decoded act. Tail lanes
  `j>=used` are not read and write `+0.0f` act, code 0 and mask bit 0. Scale is
  typed E8M0 over used lanes only, and code 255 is refused.
- `active[z][g]` is formed from decoded E4M3 code nonzero bits after the
  rounding point, ORed over the C slots of z. `force[z][g]` comes from the
  load-time static force word of the resident record and is masked to used
  lanes; `union = active | force`. No-expert route entries write zero masks.
- Active slot identity is `rec_pack(record_id, route_z) = (record_id << 16) |
  route_z`; skipped slots write `rec = 0xFFFFFFFF`, epoch, zero act row and
  zero E8M0 scales. `validate_bridge` checks plan/buffer sizes, alignment,
  overlap, every rec word and epoch; `verify_bridge_outputs` additionally checks
  E4M3 grid membership, scale validity, post-rounding active parity, force
  parity, union identity, tail bits/values and skipped clearing. Producer
  non-finite raw/activation sets `kProdNonFinite` and keeps NaN active.
- Production `make_shape` accepts only whole-expert dimensions `7168/1536/1536`
  (`G=224`, `K_live=7168`); old rank shapes return `kShape`. Synthetic tail
  shapes use `make_shape_ex` and require explicit `require_whole=false`.
- `force_from_hmnl_record` reads each scale byte and row-pair nibble byte once
  per group, counts logical bytes `N*G*17 = 5,849,088 B` for the whole record,
  and matches the A139 scale decode (`0 -> 2^-127`, `255 -> +inf`) and E2M1
  product non-finite check.
- `e8m0_to_a139_asc` converts typed scales to exact power-of-two floats
  (including `2^-127` subnormal) accepted by A139's `asc` check. Consumer owner
  may either accept the typed byte scale or convert once; a float asc copy
  costs `S*G*4 = 35,840 B` per full S=40 step versus `8,960 B` typed.

## Raw W1 mid answer and host evidence

Raw research F32 relu2 mid is invalid for W2 in general under the official
activation contract for two independent reasons:

1. Rounding point: official routed clamped relu2 rounds the clamp to BF16
   before the square and rounds the square to BF16, while research F32 mid
   keeps F32 relu2 (`Q/d147/REPORT.md` native boundary example `y=2^-70`).
2. Activation quantization: W2 consumes E4M3 values and a per-group E8M0
   scale, not raw F32 values with `asc=1.0`.

Observed host evidence (`results.txt`):

- `OLD_INPUT_COUNTEREXAMPLE raw_mid_acc=0.031250 old_bits=0x3cffffd7
  official_bits=0x3d000000 official_scale=109 bits_differ=1`: same accumulator
  group, old research F32 mid read with constant `asc=1` gives different W2
  bits from the official producer output.
- A bounded candidate scan also found a case with official E8M0 scale not 127
  and different output bits (constant `asc=1` wrong), asserted by
  `found_asc1_diff`.
- Positive conditional control: accumulator `10000.0f` saturates official
  activation to BF16 256; peak 256 gives E8M0 code 127 (`scale=1.0`), E4M3
  code `0x78` decodes to 256, research F32 mid is also 256 and active mask is
  full. Old and official W2 outputs match bitwise. Thus raw mid is valid only
  when it already equals the exact decoded E4M3 values with unit E8M0 scale,
  not as a general contract.
- Post-rounding mask counterexample:
  `POST_E4M3_ROUNDING peak_lane_active=1 tiny_lane_active=0
  raw_tiny_bf16=0x3a80 scale_code=127`. Lane 1 is BF16 `2^-10` (nonzero before
  quantization) in a block with peak 256; `2^-10` is the exact tie between
  E4M3 zero and the minimum E4M3 subnormal `2^-9`, so nearest-even rounds it
  to E4M3 zero. The producer clears bit 1 and writes decoded `+0`; a mask made
  from raw or pre-quantization mid has a false live bit and fails the oracle
  active parity check.
- Feeding a non-E4M3 raw value in `act` is rejected with `kData` by
  `verify_bridge_outputs` (in both the single-group and full whole-expert tests).

## Whole-expert and cross-build accounting

All byte counts are derived from formulas and synthetic host buffers, not
measured hardware.

- Whole expert record: `128 + 224*(1536 + 32*768) = 5,849,216 B`
  (`stride=26,112`, body `5,849,088`). W1 native bytes are also `5,849,088`
  (`5,505,024` nibbles + `344,064` scales).
- Old 3-shard records: `2*1,958,528 + 1,932,416 = 5,849,472 B`, `+256 B`
  per expert. All 37 routed layers (18,944 experts): whole
  `110,807,547,904 B` (headers `2,424,832 B`) versus shards
  `110,812,397,568 B` (headers `7,274,496 B`), saving `4,849,664 B`. Native
  routed W2 is `110,805,123,072 B`.
- Resident whole records: 171 = `1,000,215,936 B` (0.9315 GiB), 170 =
  `994,366,720 B`; 171 shard triplets = `1,000,259,712 B`. Loader map is
  `171/171/170` whole experts; producer validates the resident map explicitly.
- Load-time force precompute reads the whole HMNL body once per expert:
  `5,849,088 B`; rank 171 = `1,000,194,048 B`; all 37 layers =
  `110,805,123,072 B`. Tested on a full-size synthetic record with scale 255
  (`group 223` all forced) and scale 254 plus code 7 (`group 0` bit 31 only).
- Loader/pack peak is owned elsewhere; `Q/d168/REPORT.md` reports streaming
  mapper scratch `26,112 B` per expert and all-37 native+layout double peak
  `221,617,520,640 B` (206.397 GiB). Producer adds no weight pack and no
  weight copy.
- Per-step producer exposed traffic at full geometry `S=40, U=36, G=224`
  (all 40 slots active, 36 route entries):

| Item | Bytes |
|---|---:|
| raw accumulator read once (`40*7168*4`) | 1,146,880 |
| decoded E4M3 act write once (`40*7168*4`) | 1,146,880 |
| typed E8M0 scale write (`40*224*1`) | 8,960 |
| active + force + union mask writes (`3*36*224*4`) | 96,768 |
| force_static reads (`36*224*4`) | 32,256 |
| slot rec + epoch writes (`40*8`) | 320 |
| total separate raw/act pass | **2,432,064** |

  If fused into the W1 epilogue registers (values never materialize as a raw
  mid tensor), the raw read/write pair is avoided and the write-side traffic
  is `1,285,184 B` (`act` + scale + masks + force reads + identity).
  The raw/act alias path was executed and is bit-identical to the separate
  buffer path. Skipped slots cost `Nw1*4 = 28,672 B` act clear plus `G = 224 B`
  scale clear each; the S=40 skipped-tail-slot test cleared slot 39 and kept
  guards intact. Producer does not write `y`, `lay` or `w2_err`.
- Conditional end-to-end rule (not measured): with exposed W2 fraction `f`,
  zero-skip W2 speedup `s`, and normalized added producer/consumer overhead
  `h`, total step factor is `1/(1 - f + f/s + h)`. It reaches 3x only if
  `f*(1 - 1/s) - h >= 2/3`; necessarily `f >= 2/3 + h`. For baseline versus
  candidate commits per step `b,c` and whole-step time ratio `r`, report
  `c/(b*r)` including misses; `b=1` is not assumed. No `f,s,h,b,c,r` is
  measured here, and no speed is claimed.

## Test and negative-control results

Reproduce from `work/d186` with `bash run.sh` (sets limits and takes the core 4
lock; use `bash`, since a direct `./run.sh` under this harness inherited a
lower hard file-size limit):

```
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 \
  taskset -c 4 g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math \
  -frounding-math -Wall -Wextra -Wpedantic -Wshadow -Werror \
  d186_test.cpp -o d186_test
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 \
  taskset -c 4 ./d186_test
```

Observed after the last edit:

- g++ 16.2.1 `-O2`: `PASS d186 checks=413711` (results.txt).
- clang++ `-O2`: `PASS d186 checks=413711` (results_clang.txt).
- clang++ ASan+UBSan `-O1 -g`: `PASS d186 checks=413711`
  (results_san.txt). g++ ASan could not link on this host because
  `/usr/lib64/libasan.so.8.0.0` is absent; clang sanitizer covered the run.
- `/usr/bin/time -v`: elapsed `0:00.09`, max RSS `21,752 kB`, exit 0
  (time.txt).

Coverage executed:

- E4M3 oracle: all 256 decode codes, all 200k random F32 encodes, every
  adjacent-value midpoint and nextafter, ±448, ±0, Inf, NaN, negative sign;
  independent table-search oracle. Quantizer: 2000 random BF16 groups against
  the independent oracle, zero group, tie-to-even `2^-10` -> zero, NaN active,
  tail zeros; typed scale A139 conversion including `2^-127` subnormal and
  rejection of 0, negative and Inf.
- Tail fixture `G=3, K_live=70` (last used=6), odd W2 `Nw2=65`, skipped middle
  slot, force-only bit, force tail bit20 stripped, tail raw NaNs not read,
  output guard canaries, raw input bytes unchanged, `y`/`w2_err` untouched,
  dense versus zero-skip bit-identical for all 4 denorm modes and all rows,
  skipped slot outputs `+0`, in-place `act==raw` bit-identical. Producer
  stats: `TAIL_PRODUCER_STATS active=2 skipped=1 raw_bytes=560 act_bytes=1152
  scale_bytes=9 mask_bytes=72`.
- Full whole expert fixture `Nw1=7168, Nw2=1536, G=224`, route with shared
  expert across two slots (`C=2`), three resident records mapped on rank 1,
  slot-specific scale identity (shared route slots get different typed scales),
  per-slot oracle parity, dense versus zero-skip on sampled rows including
  row 1535 across all 4 denorm modes, and a misindexed route-z scale negative
  that changes bits/status. Producer stats:
  `WHOLE_PRODUCER_STATS slots=4 groups=672 raw_bytes=114688 act_bytes=114688
  scale_bytes=896 mask_bytes=8064 mask_words=2016 force_words=672`.
- Whole rank plan check: `171/171/170` resident map, 40 slots, `U=36` route
  (4 shared `C=2` + 32 `C=1`), `C_hist` exact, shared expert same route and
  record across tokens, nonresident expert fails `kRec`.
- Ordered arithmetic negative control: groups `+1`, `+2^24`, `-2^24` give
  A139 ordered result `1.0`; wrong ascending sequential order gives `0.0`;
  dense and zero-skip both give `1.0`. Clearing a live mask bit fails `W2_ACT`;
  clearing it and zeroing the lane changes bits.
- Stale records: old epoch rejected without deep scan (`kStale`), route swap
  rejected (`kRec|kStale`), fresh reproduce validates, stale record id changes
  W2 bits after records differ; mutated active rec, epoch, skipped rec, dirty
  skipped act/scale, flipped active/union bits all rejected when expected.
- Tails and slots: S=40 with skipped slot 39 (`skipped_mask` bit 39, 64-bit
  field) clears act/scale/rec/epoch, stats and ordered parity pass; minimal
  `G=1, K_live=1` tail clears force bit31; mask tail bit and tail act nonzero
  rejected by both verifier and ordered consumer; scale 255 rejected;
  union mismatch rejected.
- Load-time force whole record: `FORCE_WHOLE bytes=5849088 groups=224`,
  scale 255 forces full group 223, scale 254 + code 7 forces only bit 31 of
  group 0, all other groups zero; small record agrees with hand decode;
  null/G=0 rejected.
- Old-input and error controls: old 75/75/74 shapes rejected; non-E4M3 act
  rejected; `null`/unaligned/partial-overlap/lay-y overlap rejected, exact
  raw/act alias accepted; NaN raw sets `kProdNonFinite`, keeps canonical NaN
  active and nonfinite act, W2 rejects with `W2_ACT`; ring normal, busy,
  open-cancel, W1Q-cancel, both-cancel, producer error, stream error, launch
  failure paths pass.

## Negative findings and limits

- No hardware, HIP build, cross-build execution, real weights, real activation
  sparsity, or timing was run. Device `tanhf` rounding versus the host
  double-tanh model and the GPU denorm mode remain unverified by build; the
  optional HIP source is not compiled here. The host tests isolate the
  quantizer/mask contract with exact BF16 activation inputs and full oracle
  checks, so those results transfer once device activation parity is checked.
- The force precompute byte count is a logical whole-body read (`N*G*17`).
  Odd-N records touch one padding byte per nibble column pair in the row-pair
  loop; whole-expert even N has no such extra byte. Loader mapping, header
  validation and pack peak memory remain with their owners (`Q/d168`).
- The production consumer still needs to accept typed E8M0 scales or convert
  them with `e8m0_to_a139_asc`; the ordered reference here is a host oracle,
  not a delivered consumer kernel. Loader must supply the resident map and the
  static force table `[Rlay][G]` for whole records.
- No PII, personal paths, global edits, commits, binaries or scratch outside
  `work/d186`. Deleting `work/d186` removes the lane; fallback is the unchanged
  published path, with fail-fast errors on shape/rec/scale/tail/nonfinite
  faults and no silent fallback inside the producer.

## Handoff

- Coordinator E and consumer/loader owners: take `d169_bridge.hpp` as the
  producer contract and `d186_producer.hip` as optional source for the
  coordinator HIP build on the dev machine.
- Required next decisions: (1) consumer accepts typed `E8M0Scale` bytes or
  emits the exact power-of-two float `asc` copy; (2) fuse the producer into W1
  epilogue registers to avoid the raw mid tensor, or keep separate raw/act
  buffers with the charged `2,432,064 B`; (3) loader supplies resident map
  `171/171/170`, whole records and per-record force table; (4) pin device tanh
  and denorm parity on cross-build; (5) measure post-E4M3 inactive fraction and
  W2 phase fraction before any speed claim. Production remains unqualified
  without paired independent review and hardware parity.
