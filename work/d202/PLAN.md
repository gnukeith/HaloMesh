# D202 PLAN - joined D186 rounded producer -> HMNL masked consumer / dense2 differential

[Local workflow details omitted.]
no network, no HIP/Rust/Cargo build, no real weights or payloads, no edits to
pinned artifacts. Read-only inputs: `Q/d186` (`d169_bridge.hpp`), `Q/d168`
(`d168_mapper.hpp`, host staging shim), `Q/e224` (`w2.hip`,
`a139_rec_mask.patch`, `dense.hip`, patches), `Q/d183` (`w2_dense2.hip`), and
`P/{params.json,official-mxfp4_routed_experts.txt,official-mlp.txt}`.

## Decision and falsifier

Question: with the real D186 whole-expert producer output (`act` decoded E4M3
F32, typed `E8M0Scale` bytes, shared `active/force/union` masks per route entry,
packed `rec = (record << 16) | route_z`), can the actual G224 A139 masked reader
(with rec-slot mapping) and D183 unmasked `dense2` consume the same inputs and
produce every output word bit-identical to an independent scalar oracle and the
unchanged dense reference, with all errors detected before publish?

Falsifier (one counterexample kills the claim): any single output bit mismatch
in any `[slot][row]` word of masked, dense2, unchanged dense, or oracle; any
mismatched kernel error status (`shape/activity/scale/result`); any
pre-publish validation error on a clean fixture; or any deliberately poisoned
input that is not rejected before publish or not caught by the consumer status.
Also test the harness itself by flipping one output bit and one status bit and
confirming it reports exactly the mismatch.

## Negative branch: exact native adapter

The pinned types/layouts do not match directly:

- D186 emits `E8M0Scale` (`uint8_t` per slot/group); A139/dense2 consume
  `float asc` (valid: nonzero finite power of two, including `2^-127`).
- D186 masks are shared `[U][G]` per route entry and slot identity is `rec[S]`;
  unmodified A139 `w2.hip` expects per-slot mask/lay indexing, and dense2 has no
  `rec` argument and indexes `lay[slot]`.
- D168 mapper creates whole-expert HMNL v1 records (`5,849,216 B` each) while
  dense2 requires one record per slot.

Adapter delivered here, minimal and exact:
1. Scale adapter: validate code `<=254`, decode exactly `code 0 -> 0x00400000`
   (`2^-127`), `code 1..254 -> code << 23`, reject anything not accepted by
   the A139 asc rule. No activation reconstruction.
2. Mask/rec: pass D186 `union_mask[U][G]` and `rec[S]` directly to the patched
   A139 reader (zero copy); validate `union == active | force`, post-E4M3 active
   bits, tails, rec/epoch and record deep validation before publish.
3. Unmasked record adapter: materialize slot-major `lay[slot]` by exact byte
   copy of the record selected by `rec_record(rec[slot])` for dense2 and
   unchanged dense. This copy is charged (bytes, peak memory, time) and called
   out as the main integration cost; a production rec-aware unmasked kernel
   removes it.

No activation, scale or mask is reconstructed outside the D186 producer except
the independent scalar oracle used to check it.

## Fixtures and controls

- Full whole-expert geometry: `Nw1=7168, Kw1=1536, Nw2=1536, G=224,
  K_live=7168`, HMNL record `5,849,216 B`, `Rlay=U` local resident records
  (selected experts mapped into 512-expert namespace), D168 mapper configured
  `g_max=224`.
- Shared-slot route fixtures, cumulative memory accounting:
  `U=1 (M=4,top_k=1,S=4,C=4)`, `U=2 (M=2,top_k=2,S=4,C=2, interleaved)`,
  `U=4 (M=4,top_k=2,S=8,C=2, interleaved)`,
  `U=8 (M=4,top_k=4,S=16,C=2, interleaved)`.
- Full-width synthetic F32 accumulator values include `0.03125`, finite
  negative values (including `-0.0`), negative-only groups, F32 subnormals,
  BF16 subnormal activations (`raw 2^-64`), E4M3 subnormal codes (`raw` tuned
  group), E8M0 scale 0, non-unit scales, force-only bits (row scale 254 in an
  all-zero activation group), and a mixed tie-to-zero group (`10000` peak plus
  `0.03125` -> `2^-10` rounds to E4M3 zero).
- Consumers: actual G224 patched A139 masked reader (`w2_a139_mask224.hip`,
  with rec-slot mapping), actual D183 `dense2`, unchanged `dense.hip` reference.
  Default mode 3 for all U; modes 0..3 on the smallest shared fixture.
- Independent scalar oracle: independent table-search E4M3 encoder/decoder,
  BF16 RNE, pinned double-tanh activation, quantizer/mask/force recomputation
  from raw + packed records; independent W2 ordered arithmetic (`q=(j/2)%4`,
  FMA, `(v*asc)*ws`, wave g mod 8, finish tree) for all slots/rows/modes.
- Negative/poison controls: stale mask bit (extra post-E4M3 zero bit and cleared
  live bit), inactive-group scale poisoned with code 255 / float 0 / +inf,
  slot permutation (pre-publish rec swap and kernel rec swap), weight scale 255
  error status, one-bit output/status mutation self-test.
- Competitor: pre-E4M3 rounded mask path (extra live bit at the 0.03125 tie
  lane), plus old pre-quantization activation + unit asc on a weight witness
  where it changes an output word. Reference is unchanged dense.

## Byte / error accounting and timing

Report every logical transform/temporary byte: D168 mapper scratch
(`26,112 B`), one native expert temp (`5,849,088 B` reused), staged and
published records (`Rlay*5,849,216 B` each), D186 producer buffers/statistics,
adapter float asc (`S*G*4 B`), slot-major lay copy (`S*5,849,216 B`), y outputs
and oracle; separate batch setup, D168 packing, producer, adapter, each kernel
replay and oracle phases. Count pre-publish validation errors (record deep
validation, producer verifier, scale/rec/mask adapter checks) and require zero
on clean fixtures. Guard canaries on inputs/outputs; logical bytes are counted
without guard padding. Memory is scope-freed per fixture; cumulative logical
allocation and peak live bytes are reported and must stay below 450 MiB RSS.

Deliverables: `PLAN.md`, `REPORT.md`, `run.sh`, `d202_join_check.cpp`,
`src/` pinned copies (`d169_bridge.hpp`, `d168_mapper.hpp`,
`w2_a139_mask224.hip`, `w2_dense2.hip`, `dense_orig.hip`), `inputs.sha256`,
`manifest.sha256`, `results.txt`, `time.txt`. No binaries retained, no commits.
Disposition: PASS if every clean word/status matches and every negative control
is detected; otherwise preserve the first mismatching bit/error and report the
disproof. Next integration: Coordinator E should give `dense2` the same
rec-slot indirection as the patched masked reader (removing slot-major lay
copy traffic), cross-build the patched G224 reader/dense2 on the dev machine,
and run matched device differential/timing with producer outputs before any
spend claim.
