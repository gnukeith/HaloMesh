# D202 REPORT - joined D186 rounded producer -> HMNL masked/dense2 differential

## Decision and scope

Implemented and ran the joined producer-to-consumer differential in `work/d202`
only. The real D186 whole-expert producer (`d169_bridge.hpp`, sha256
`22eb869c...`) was run on full-width synthetic F32 accumulators for whole
geometry `Nw1=7168, Kw1=1536, Nw2=1536, G=224, K_live=7168`. Its outputs
(decoded E4M3 `act`, typed `E8M0Scale` bytes, shared `active/force/union` masks
per route entry, packed `rec = (record << 16) | route_z`) were fed to:

- the actual G224 A139 masked reader with the `a139_rec_mask.patch` rec-slot
  hunks applied (`src/w2_a139_mask224.hip`, host replay shim modeled on
  `Q/d168/d168_mapper_test.cpp`);
- the actual D183 unmasked `w2_dense2.hip` with the same records, activations
  and adapted scales;
- the unchanged `dense.hip` reference (`src/dense_orig.hip`) with the same
  inputs;
- an independent scalar oracle (table-search E4M3 codec, BF16 RNE, pinned
  double-tanh activation, independent quantizer/mask/force scan, independent
  ordered W2 arithmetic in all 4 denorm modes).

No activation is reconstructed outside the D186 producer except the
independent oracle. No pinned artifact was changed. No binaries, commits,
network, HIP build, target access, real weights, or scratch outside `work/d202`
were used.

Status: **PASS**. Every clean output word and error status matched across
masked, dense2, unchanged dense and oracle; all poison/negative controls were
detected before publish or by the consumer status; one-bit and one-status-bit
harness self-tests were detected.

## Inputs, pins, and limits

Pinned manifest checks run at start (all OK, `sha256sum -c --quiet`):
`Q/d186/manifest.sha256`, `Q/d183/manifest.sha256`, `Q/e224/manifest.sha256`.

Read-only inputs and hashes:
- `Q/d186/d169_bridge.hpp` `22eb869c9daac84d5622c3bc78c6be856a3d6340ee83e03acf3f91f6ae737d70`
- `Q/d168/d168_mapper.hpp` `0d752be78ac5624305d6ab04afeaec41739d6f3c2e31868e75825e9fa36490ec`
- `Q/e224/w2.hip` `e1e8fa99869dd7ee6f7768e0fc84b2cb64aff9b0fdef1ce9a92c44f5bfe12760`
- `Q/e224/a139_rec_mask.patch` `a59290f1edef277d22412cfc24fd4dcc4de5efc558f2eba9716e6128169f1f40`
- `Q/e224/dense.hip` `d7be937bdac329df4acaaf67b7aaa9ca1f0685889a3ba162c7c19301b0480081`
- `Q/d183/w2_dense2.hip` `f88ab9e5cb15c0d97269de738a2640c557cbafe277cb18ce52a671cb69e43503`
- `P/params.json` `3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65`
- `P/official-mxfp4_routed_experts.txt` `0fe6a4e0d48eb93d4569e0077fbae2b857e0bbfbc5c864238ffc0d290c5f1624`
- `P/official-mlp.txt` `fa90acbee467dc966ccf4ae367a70ad4b2ea9d43ef04d0fba81ef44ae6dbc1a7`

Local derived source: `src/w2_a139_mask224.hip`
`cddd6ebc56dbdf66c47969690b18f9817dd96eccabb9b90d9323126ea3ad1170`. It is
`Q/e224/w2.hip` with the `stage` and `hm_w2_nm_fast8` hunks of
`a139_rec_mask.patch` applied, preserving `G_MAX=224` explicit instantiation;
the HIP-only launch wrapper is omitted because host replay calls the kernel
directly. All other `src/` files are byte-identical copies of pinned inputs;
`inputs.sha256` pins the local copies.

Limits and flags: core 2, `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2`,
`ulimit -c 0 -f 16384`, `TMPDIR=work/d202/tmp`, `PYTHONDONTWRITEBYTECODE=1`,
no network/services/HIP/Rust/Cargo. Compiler flags:
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`
(GCC 16.2.1 20261029).

Reproduce from this directory: `bash run.sh`.
Run output: `PASS d202 checks=289920 words=67584 fixtures=4`, elapsed
`10.88 s`, exit 0, maximum RSS `198,820 kB` (`time.txt`). `run.sh` compiles and
runs under the core 2 lock and removes its binary/scratch directory.

## Negative branch: exact native adapter

The pinned types/layouts are not directly compatible, so the negative branch
was taken and the minimal exact native adapter delivered in `d202_join_check.cpp`:

1. **Typed scale -> float asc**: D186 emits `E8M0Scale` bytes per slot/group;
   A139/dense2 consume `float asc`. The adapter rejects code `>254`, decodes
   exactly `code 0 -> 0x00400000` (`2^-127`), `code 1..254 -> code << 23`, and
   verifies the A139 `asc` rule (nonzero finite power of two) for every scale.
   This is a pure power-of-two representation change, no arithmetic
   approximation.
2. **Mask/rec**: D186 `union_mask[U][G]` and `rec[S]` feed the patched A139
   reader directly with zero copy. Pre-publish validation checks producer
   verification, adapter scale validity, rec/epoch parity, active/force/union
   parity, E4M3 grid membership, tails, and record deep validation plus exact
   inverse.
3. **Unmasked record adapter**: dense2 and unchanged dense have no `rec`
   argument and index `lay[slot]`. The adapter materializes slot-major
   `lay[slot]` by exact byte copy from the published record selected by
   `rec_record(rec[slot])`. This temporary is charged below; it is the main
   integration cost (see next integration).

## Fixtures, witnesses, and clean differential

Full-width synthetic accumulator values were generated deterministically per
slot/group/lane, including `0.03125`, finite negatives (`-0.03125`, `-1`,
`-10000`, negative zero), F32 subnormals (`0x00000001`, `0x00400000`,
`0x80000001`), `2^-64` (BF16 subnormal activation `0x0020`), a `2^-10` peak
group with `0x36350000` (E4M3 subnormal code 1), a peak-256 plus `0.03125`
tie-to-zero group (official post-E4M3 bit 1 cleared), negative-only groups
(scale code 0), and an all-zero-activation group with a row scale-254/code-6
force row (union force-only bits `0xffffffff`).

| U | M/top_k | S | Rlay | sharing | modes | output words compared | oracle producer words |
|---:|---|---:|---:|---|---|---:|---:|
| 1 | 4/1 | 4 | 1 | C=4 (one expert) | 0,1,2,3 | 24,576 | 30,472 |
| 2 | 2/2 | 4 | 2 | C=2, interleaved | 3 | 6,144 | 31,368 |
| 4 | 4/2 | 8 | 4 | C=2, interleaved | 3 | 12,288 | 62,736 |
| 8 | 4/4 | 16 | 8 | C=2, interleaved | 3 | 24,576 | 125,472 |

Totals: 4 fixtures, 67,584 output words compared per implementation stream
(masked, dense2, unchanged dense, oracle; pairwise masked==dense2 also
checked), 250,048 producer output words checked against the independent
producer oracle, 289,920 assertions.

Observed witness counts (U=8; U=1,2,4 are proportional/lower):
`raw03125=5944 raw_neg=34232 raw_sub=1818 raw_negzero=5647
bf16_subnormal=528 pre_round_zero=11413 tie_scale127=10671
e4m3_subnormal=5481 scale_zero=48 scale_non127=212 force_only_bits=256`.
All fixtures satisfied the required special witness checks (the competitor
fixture intentionally uses zero weights, so it skips the force-bit witness
requirement only).

Every clean fixture mode had all four implementations return status 0 and
`mismatches=0` across every output word. The unchanged `dense_orig` reference
matched the oracle and dense2 word-for-word on every fixture/mode, including
all four denorm flush combinations on U=1.

## Byte, memory, error, and timing accounting

All counts are logical bytes from harness formulas; guard bytes (128 B per
buffer) and per-object allocator overhead are excluded. Batch setup and D168
packing are reported separately.

Fixture account table (bytes):

| U | S | Rlay | setup | pack | validate | adapter | logical peak |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 1 | 5,963,776 | 35,095,168 | 41,060,992 | 46,798,208 | 29,508,136 |
| 2 | 4 | 2 | 11,812,864 | 70,190,336 | 82,007,296 | 46,798,208 | 35,360,936 |
| 4 | 8 | 4 | 23,625,728 | 140,380,672 | 164,014,592 | 93,596,416 | 70,721,864 |
| 8 | 16 | 8 | 47,251,456 | 280,761,344 | 328,029,184 | 187,192,832 | 141,443,720 |

Definitions:
- `setup` = synthetic raw input `S*7168*4` + load-time `force_from_hmnl`
  read `Rlay*5,849,088` (e.g. U8: 458,752 + 46,792,704 = 47,251,456).
- `pack` (separate from setup) per record = native weight+scale read
  `5,849,088` + D168 HMNL write `5,849,216` + staging copy read+write
  `2*5,849,216` + publish read+write `2*5,849,216` = `35,095,168` per record.
  D168 mapper retained scratch is one block `26,112 B`; staged and published
  lay are `Rlay*5,849,216` each (U8: 46,793,728 each).
- `validate` per record counts deep record validation (`2*body` upper-bound
  formula; structural/padding plus FNV body) + unmap/inverse (`3*body` read +
  native check write) + independent force scan (`body`) + producer verifier
  buffers (`S*Nw1*4 + U*G*12`). Every record was deep-validated and
  byte-inverted before publish; any failure aborts before publish.
- `adapter` = typed scale read `S*G` + float asc write `S*G*4` + slot-major
  dense lay copy read+write `2*S*5,849,216`. `adapter_asc` temp is
  `S*G*4` (U8: 14,336 B); `adapter_dense_lay` temp is `S*5,849,216`
  (U8: 93,587,456 B; U1..U2: 23,396,864 B; U4: 46,793,728 B). Masked kernel
  needs zero mask/rec staging (uses D186 `union_mask` and `rec` directly).
- Producer stats (U8): raw `458,752 B`, act `458,752 B`, typed scale `3,584 B`,
  three masks `21,504 B`, force reads `7,168 B`, rec/epoch writes `128 B`.
  At full `S=40,U=36` projection from the same formulas: raw `1,146,880`,
  act `1,146,880`, scale `8,960`, masks `96,768`, force reads `32,256`,
  rec/epoch `320`; float asc temp `35,840 B`. The dense slot-lay staging
  would be `S*5,849,216 = 233,968,640 B` temporary and `467,937,280 B` copy
  traffic per step at S=40, the dominant adapter cost.
- Outputs: masked, dense2, dense and oracle each `S*Nw2*4` (U8: 98,304 B).
- Memory: cumulative logical bytes across the four fixtures
  `277,034,656 B`; peak logical live `141,443,720 B` (134.9 MiB); measured
  RSS `198,820 kB` (194.2 MiB), below the 450 MiB cap. Fixtures are freed
  sequentially; peak live at U8 includes published records and the dense
  slot-lay copy.

Pre-publish validation counters: all clean fixtures report
`VALIDATE ... errors_before_publish=0 producer_verify=0 adapter_scale=0
rec_epoch=0 mask_parity=0 record_deep_failures=0`.
Any non-zero validation error or kernel status discards the batch and does not
publish outputs.

Timing (`TIME_MS`, host CPU replay, milliseconds per fixture; U1 includes four
modes, others one mode):
- U1: setup 9.79, pack 38.26, produce 0.65, adapter 3.67, masked 1393.34,
  dense2 1418.43, dense 1253.15, oracle 1055.32.
- U2: setup 27.75, pack 103.13, produce 0.78, adapter 5.67, masked 203.38,
  dense2 217.43, dense 204.74, oracle 234.81.
- U4: setup 60.27, pack 208.63, produce 1.44, adapter 9.71, masked 224.19,
  dense2 256.43, dense 226.91, oracle 370.29.
- U8: setup 82.31, pack 313.58, produce 2.58, adapter 22.51, masked 440.23,
  dense2 517.37, dense 461.69, oracle 662.55.
Total process elapsed 10.88 s (includes negative/competitor controls).

## Negative controls, competitor, and falsifier evidence

All controls ran against full geometry with the actual kernels or the
pre-publish verifier; expected detection matched observed:

- **Stale mask, extra post-E4M3 zero bit**: group 0 lane 1 (the `0.03125`
  tie-to-zero lane). `verify_bridge_outputs` returned `kData=8192` (bit 13)
  before publish; masked kernel alone returned `err=0` (conservative stale bit
  accepted), proving pre-publish mask parity validation is required to reject
  this stale mask.
- **Stale mask, cleared live bit**: group 0 lane 0. Pre-publish `kData=8192`;
  bypassing validation gave masked kernel `err=2` (activity) and output
  mismatch.
- **Inactive scale**: group 3 has all-zero activation and scale code 0.
  Poisoned typed code 255 was rejected pre-publish with `kScale=512` (bit 9).
  Float asc `0.0` on that inactive group gave masked/dense2/oracle `err=4`
  (scale) with exact status parity; float `+inf` gave masked/dense2 `err=12`
  (scale|result) because `0*inf` in the reduction. Consumers do not skip
  inactive-group scale validation.
- **Slot permutation**: swapped rec slots 0 and 1 in the U=2 fixture. Pre-publish
  `validate_bridge` returned `kRec=16` (bit 4); kernel-level masked with swapped
  rec returned `err=2` and `3072` mismatched output words against the clean
  oracle.
- **Weight scale 255**: mutated row 0 group 0 scale byte to 255 (legal opaque
  payload). Masked, dense2 and oracle all returned `err=12` exactly
  (scale|result); consumer status rejects before publish.
- **One-bit/status self-test**: flipping bit 0 of word 7 was detected as
  exactly 1 word mismatch; flipping status `0 -> 4` was detected as exactly 1
  status mismatch (`SELF_TEST one_bit_mismatches=1 status_mismatches=1`).
- **Competitor pre-rounded mask**: on the tie witness (`raw 0.03125` lane),
  official post-E4M3 mask is `0xae12d801`, pre-E4M3 BF16-nonzero mask is
  `0xae92d823`, differing at `0x00800022` (includes tie lane bit 1). Pre-publish
  verifier rejects the pre-rounded mask with `kData=8192`. Pure mask swap with
  official rounded act gives the same W2 word (`mask_swap_y_equal=1`) because
  the extra live lanes are zero after quantization, but fails mask parity; the
  old path using pre-quantization BF16 activation + unit `asc` changes row0
  output from official/dense `0x00000000` to `0x3a800000` (`2^-10`), a concrete
  one-word mismatch (`old_diff=1`, `old_y0=0x3a800000`).

Reference was unchanged `dense.hip` on the same staged inputs; it matched the
oracle and dense2 on every word. The competitor pre-rounded mask is disproved
both by pre-publish parity error and by the old-path output word mismatch.

## Unknowns and gaps

- CPU host replay only. No HIP build, device execution, gfx1151 codegen,
  device denormal mode, or device `tanhf` rounding was verified. Host double
  tanh is the pinned D186 convention; device tanh/denorm parity remains open.
- Host replay uses the same two-pass `__syncthreads` staging shim as
  `d168_mapper_test.cpp`; it models kernel arithmetic/status, not GPU
  synchronization timing, occupancy, or memory system behavior.
- Only GCC 16.2.1 O3 was run here; no clang, ASan, UBSan, or HIP cross-build
  was run in this assignment.
- Skipped slots were not tested here: D186 writes `rec=0xFFFFFFFF` for a skipped
  slot, while the patched A139 reader treats any rec out of `[0,U_lay)` as
  `shape=1`. Production needs explicit skip-slot handling or host compaction.
- The dense2/unchanged dense slot-major lay copy is an adapter consequence of
  their lack of `rec` indirection; it does not exist in production and is
  charged above. Real loader residency (171/171/170 across 3 ranks), real
  activation sparsity, and hardware timing are not measured here.
- No PII, real weights, payloads, network, or commits. Everything is confined
  to `work/d202`; deleting `work/d202` removes the lane.

## Handoff and precise next integration for coordinator E

Deliverables pinned by `manifest.sha256`: `PLAN.md`, `REPORT.md`, `run.sh`,
`d202_join_check.cpp`, `src/{d169_bridge.hpp,d168_mapper.hpp,w2_a139_mask224.hip,w2_dense2.hip,dense_orig.hip}`,
`inputs.sha256`, `results.txt`, `time.txt`. The artifact is independently
runnable with `bash work/d202/run.sh` from the worktree.

Precise next integration for Coordinator E:
1. **Make unmasked dense2 rec-aware** (mirror the `a139_rec_mask.patch`
   slot->route/lay mapping) so it reads D186 published `lay[record]` directly.
   This removes the charged `S*rec_bytes` slot-major copy (`93,587,456 B` temp
   at S=16; projected `233,968,640 B` temp and `467,937,280 B` traffic at
   S=40). Keep `w2=a139_rec_mask224.hip` behavior and unchanged dense reference
   for the device differential.
2. **Decide consumer scale representation**: either consume typed
   `E8M0Scale` bytes directly (preferred, saves `S*G*4` float asc temp,
   `35,840 B` at S=40) or materialize the exact `asc` adapter copy; keep
   inactive-group scale validation in the consumer or host pre-publish check.
3. **Define skipped-slot handling** for `rec=0xFFFFFFFF` in the consumer
   contract (explicit skip path or host compaction) and add a device test for
   it; current A139 rec-mask reader returns shape on the sentinel.
4. **Named next test (coordinator E)**: cross-build
   `src/w2_a139_mask224.hip` and rec-aware `dense2` with the D186 producer on
   the dev machine (`hipcc -O3 -DNDEBUG -std=c++20 -ffp-contract=off
   -fno-fast-math -fno-gpu-flush-denormals-to-zero
   -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 --offload-arch=gfx1151`),
   then run a matched device word/status differential on the full 3-rank
   `171/171/170` resident layout with `U=36, S=40` producer outputs, comparing
   every output word and error tag against unchanged dense and the scalar
   oracle, including stale-mask, inactive-scale, slot-permutation, and
   skipped-slot faults. Only after exact parity and independent review should
   timing be measured.
