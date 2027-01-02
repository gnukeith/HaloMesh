# d156: greedy certificate pruning on the real F6 head

## Verdict

For **Consumer A**, the normal all-greedy F6 head path with `AddMain=false`,
`K=5120`, `rows<=16`, fresh summaries over decoded BF16 weights and current
activations, the certificate interval encloses the actual F6 dot product. No
counterexample was found to the bound or to skip/tie/zero/nonfinite behavior in
that scope. The executable controls pass for all F6 row shapes and rotations.

Outside that scope the certificate as modeled by `a134/proof.cpp` is not
preserved by itself:

- **Markov `AddMain=true` shape:** dot-only pruning false-prunes a biased winner
  (`base_pick=1`, dot-only `0`, bias-aware `1`).
- **Stale or unvalidated metadata:** a valid old summary causes both a wrong
  finite pick and masked nonfinite error.
- **Sampled or mixed batches:** the same greedy certificate skips rows that
  change the sampled distribution (`p(token1)` changes from `4.53958e-5` to
  `0.268932`). F6 is already gated to `all_greedy` in `V/runtime/src/forward.cpp:2296-2301`;
  that gate must remain closed for sampled/mixed consumers.
- **Per-step validation of skipped rows:** validating the certificate against
  stored bytes requires reading every encoded element of the skipped row, so
  weight bytes cannot decrease; only trusted load-time metadata avoids it.

Evidence level: **L1 math + L2 host simulation**. Both `g++` and `clang++`
built the same host model and produced byte-identical results. No HIP build,
target execution, network, model payload, or checkout source edit was used.
This is not a formal review. I did not read `a134/REPORT.md`, `a134/PLAN.md`,
or `a134/results.txt`; only the executable sources `A134/proof.cpp` and
`A134/replay.sh`, plus V sources, were used.

## Inputs and source facts

V = `reference-v8/kernels`; A134 = `compare-v1/a134`.

- Real kernel `k_head_gemv_argmax<R, Packed, AddMain, Exact, SmNt>`:
  `V/runtime/src/runtime_ops.hip:3139-3291`.
  - Four columns per block, 32 lanes per column, `groups=k/8`,
    `shift=(col*8)%groups` for `k>=2048 && k%1024==0`:
    `:3151-3183`.
  - Packed zip3 and raw BF16 paths both feed the same
    `accum(g, v)` order; packed paths are `:3184-3220`, raw `:3221-3233`.
  - `fmaf` 4-chain accumulation, `dense_sum`, `sum_wave` reduction, finite
    rejection, and `AddMain` bias at `:3167-3183`, `:3234-3248`, `:3260-3271`.
  - `shortlist_key`/`decode_shortlist_key` tie, zero, and NaN rules at
    `V/runtime/src/runtime_internal.hpp:170-189`,
    `V/runtime/src/collectives.cpp:859-905`, and
    `V/runtime/src/runtime_ops.hip:3260-3290`.
  - Row dispatch: `rows 1..9` use exact `R=rows`; `rows 10..16` use
    `<8,false>` with padded rows skipped; `Packed`, `AddMain`, `SmNt` switches
    at `V/runtime/src/runtime_ops.hip:5074-5121`.
- Caller Consumer A gate: `V/runtime/src/forward.cpp:2296-2325` requires
  `head.all_greedy`, `head.size<=16`, BF16 full head, `cols==kHidden`,
  `head_rows<=65535`, and zip3 or 16-byte-aligned raw pointer.
- Markov Consumer B gate: `V/runtime/src/spec.cpp:576,582-591` uses the same
  F6 kernel with `cols=dim=256` and passes `e.index_logits` / `indices`, so
  `AddMain=true`.
- Geometry and sharding: `kHidden=5120`, `kVocab=129280`, `kPickError=129280`
  at `V/runtime/src/runtime_internal.hpp:36-39`; 32-aligned shard extents give
  local rows `43104, 43104, 43072` and offsets `0, 43104, 86208`
  (`V/runtime/src/math.cpp:19-26`, `V/runtime/src/loader.cpp:442-449,490-491`).
- Packed decode: `V/hip/packed.hpp:115-159,173-195`; HMZ3 header/layout
  `V/include/halomesh_kernels.h:86-103` and
  `V/runtime/src/loader.cpp:1245-1270`. The header states compressed
  representations must be checked against published bits at load time.
- Reduction helpers: `V/hip/formats.hpp:61-66`, `V/hip/wave.hpp:52-61`,
  `V/hip/packed.hpp:43-45`.
- Reference model in `A134/proof.cpp:21-60` (score, summarize, bound, skip) and
  its own fixtures at `:119-235`; `A134/replay.sh` builds `proof.cpp` with GCC
  and Clang with `-fno-fast-math -ffp-contract=off`.

## Hypothesis, rival, and independent tests

H1: with valid fresh summaries, the interval in `A134/proof.cpp:51-60` encloses
the real F6 FP32 dot product for every rotation and every shape of Consumer A,
and skip preserves token, score, tie order, signed-zero behavior, and error
status.

Rival: packed decode, shape switches, rounding, signed zero, ties, nonfinite
inputs, stale metadata, or another F6 shape breaks it.

Executable artifact: `work/d156/study.cpp` plus `work/d156/f6_model.hpp`.
Reproduce on core 7 with:

```bash
./work/d156/run.sh
```

`run.sh` sets `ulimit -c 0 -f 16384 -v 665600`, holds
`flock -x .../limits/7`, pins `taskset -c 7`, uses its own folder as `TMPDIR`,
and serializes one job. It compiles and runs the normal study with both
compilers, requires byte-identical normal output, then requires eight mutation
controls to exit nonzero.

### 1. Packed dot product and rotation order

- Independent value-level F6 lane model vs the reference order in
  `A134/proof.cpp:21-38`: **3840/3840 bitwise equal** over 48 random eligible
  BF16 vector pairs times all 80 rotation classes.
- Rotation traversal covers all 640 groups once for every class; the 80-class
  period holds across local rows 0..43103 (`traversal: K=5120 period=80
  local_last_shift=504 K=256_shift=0 groups=32`).
- Independently implemented HMZ3 encode/decode over all 16-bit patterns and
  escapes: **0 decoded mismatches**, escaped bytes exercised, and decoded-vs-raw
  F6 dots matched for all 80 rotations (`zip3: decoded_mismatch=0
  escaped_bytes=4986 packed_dot_mismatch=0`).
- `Rows<=6` and `Rows>6` packed branches and the raw branch all call
  `accum(gidx(step), v)` in the same per-lane step order
  (`V/runtime/src/runtime_ops.hip:3196-3232`); no separate rounding path.

### 2. Rounding bound and adversarial metadata

For admissible inputs (`0` or `[2^-32,2^32]`, BF16 bits), every BF16 product is
exact in FP32 (8-bit significand product fits 24 bits; exponent `[-64,64]` is
normal). The F6 chain has at most 40 FMAs per lane, 3 `dense_sum` adds, and 5
`sum_wave` tree adds. With `u=2^-24`, `gamma_tail = 5119u/(1-5119u)`,
`gamma_dot = 48u/(1-48u)`, and endpoint rounding `4u`, the executable margin
check is:

```text
rounding_bound: gamma_tail=0.0003052093009 gamma_dot=2.86103113469e-06
endpoint=2.38419e-07 required=0.000308308750614 d=0.0009765625 margin=3.167482x
```

The adversarial case `w[1]=2^32`, `w[2..5119]=2^8`, `x[1..5119]=2^32` makes the
FP32 sequential tail sum drop every half-ULP term:

```text
tail_rounding: meta_tail=0x1p+32 exact_tail=4296277504
actual_max=0x1.0014p+64 bound=[-0x1.004p+64,0x1.004p+64]
no_d_hi=0x1p+64
```

The true tail is larger than metadata (`4296277504 > 4294967296`), actual F6
copies exceed the `d=0` bound `2^64`, and remain inside the real bound. The
`no_d_margin` mutation is rejected by this test. All 3840 random enclosures
passed; the adversarial tail case also passed. Minimum normalized slack was
`0x1.f5a8c99bd3876p-2` (about 0.49). Extreme accepted pivots `2^-64` and `2^64`
are enclosed; inputs just outside the range, nonfinite values, and non-BF16
bits make the summary invalid (`tail=-1`), producing `[-inf,+inf]` and no skip.

### 3. Shape switches, ties, signed zero, nonfinite

- Pattern-world simulation uses real local extents `43104/43104/43072`, exact
  three-rank offsets, block-of-4 wave reduction, `shortlist_key`, and
  cross-rank exchange tie rules. For `M=1,4,6,7,8,9,16`, 28 worlds all matched
  baseline on token, finite score bits, and error status (`world_shapes ...
  worlds=28 all_equal=1`). `Exact/padded` test confirms `M=1..9` use exact
  `R=M`, `M=10..15` skip padded row 15, and `M=16` evaluates row 15.
- Tie checks: equal scores with lower ID are not skipped; equal scores with
  higher ID are; anchor row is not skipped; overlapping intervals are not
  skipped. `TieExact` selects global token 50 with score 8; `TieCross` selects
  token 81 on rank 0 on a cross-rank tie. `tie_ge` mutation fails.
- Signed zero: `shortlist_key(+0)==shortlist_key(-0)` and decode yields `+0`;
  `Zero` world with `+0` and `-0` activation rows selects lower token 0 with
  `+0` score, and pruning equals baseline. `no_zero` mutation fails.
- Nonfinite: invalid weight row or `NaN`/out-of-range activation disables
  pruning (`err_visited=1/1/2`, `out_visited=43104/43104/43072`,
  `xnan_visited=43104/43104/43072`); error status matches baseline. All
  accepted finite dots stay below `5120*2^64`, so no accepted finite-input case
  can overflow to nonfinite.
- Dense same-summary rows (pivot 0, tail 5119) have actual scores 1 and 5119;
  interval bounds cannot distinguish them, so all 43104/43104/43072 rows are
  read (`Dense` all-miss). A shared bonus row with `x[0]=0` also disables the
  shared prune for all rows (`M=16` visits all rows). Both are correctness-safe
  negative performance results for certificate pruning.

### 4. Counterexamples outside Consumer A scope

- **Markov `AddMain=true` (`K=256`, `n_local=43104`):** `base_pick=1`,
  `dot_only_pick=0`, `bias_aware_pick=1`, `dot=0`. The dot-only certificate
  skips the biased winner; reading exact bias and adding it to the interval
  (and not skipping nonfinite bias) restores the winner. The `addmain_pruned`
  control is rejected.
- **Stale metadata:** old zeros for a mutated row pivot 2 cause a finite wrong
  pick; mutated `+Infinity` masks the nonfinite error; fresh summary rejects
  both skips (`stale_meta: finite_wrong_pick=1 nonfinite_masked=1
  fresh_rejects_skip=1`). `stale_honored` fails.
- **Sampled/mixed:** two non-maximum rows with scores 0 and 9 both pass the
  greedy skip vs witness 10, yet full softmax `p(token1)` is `4.53958e-5` vs
  `0.268932` (`delta=0.268887`). `sampled_pruned` fails. Sample mode needs
  all logits; mixed batches already bypass F6.
- **Block/wave engineering controls:** skipped waves must be initialized to
  `-Infinity`/`UINT32_MAX` and empty blocks must still increment
  `done_counts`; otherwise block reduction picks stale wave 1 or completion
  never reaches 3 blocks (`block_protocol: done_correct=3 done_early_return=1
  proper_wave_pick=0 stale_wave_pick=1`).

All eight negative controls are preserved in `controls.txt`; the normal run is
in `results.txt`.

## First point where reading skipped bytes is unavoidable

Two trust models have different answers.

1. **Trusted load-time summaries.** The load-time rule in
   `V/include/halomesh_kernels.h:103` requires compressed weights to be checked
   against published bits. If the summary is generated during that same trusted
   load/decode pass and bound to the immutable tensor, the first unavoidable
   read occurs **at load/validation**, not during decode. Decode then reads no
   skipped weight bytes; it reads only per-row metadata. The loader's existing
   `zip3_view` (`V/runtime/src/loader.cpp:1245-1270`) checks structure, block
   counts, and escape prefixes, not full decoded equality, so a dedicated
   trusted scan is required unless that check already decodes every value.
  One-time scan cost per rank for rank 0 is `331,038,720` compressed bytes
  (`7680` base bytes/row, no escapes) or `441,384,960` raw BF16 bytes, plus
  escapes and the 41-byte fixed header/sentinel overhead (40 bytes precede
  `sign_mantissa`). Summary metadata is `344,832` bytes/rank at 8 bytes/row;
  all vocabulary metadata is `1,034,240` bytes.
2. **Untrusted or stale summaries.** Once metadata is not trusted, the first
   skipped row cannot be skipped safely until all of its encoded rows are read.
   The first byte of a zip3 row is needed to decode the pivot only if the pivot
   is not stored; block 0 needs 1 sign/mantissa byte plus 12 plane bytes plus 4
   prefix bytes (`17` bytes, `18` if element 0 is escaped, plus the shared
   40-byte header before `sign_mantissa`). Validating the tail sum needs every
   block of that row:
   `K + (K/32)*(12+4) + E_row = 7680 + E_row` logical bytes (raw: `10240`).
   Any unread later element can be large at the last tail position; the
   executable `partial_validation` case skips on zeros then gets actual
   `2^32` from `w[5119]=2^32` (`prefix_skip=1 fresh_no_skip=1 actual=0x1p+32`).
   A per-step validation therefore reads every row exactly once, either for
   the dot or for validation: total weight bytes are baseline `+ 8` bytes/row,
   never a saving, with extra decode/sum work. A cryptographic digest does not
   reduce this read cost; it only moves the trust anchor to load/manifest time.

For the trusted path, if fraction `p` of rows is skipped and `W` is row bytes,
the decode-side weight+metadata byte ratio is `1 + 8/W - p`; break-even is
`p > 0.104167%` for zip3 base rows (`8/7680`) or `0.078125%` for raw rows
(`8/10240`), before accounting for escape bytes, cache-line rounding, bound
compute, and metadata load amortization. Computing the activation summary adds
`M*10240 + 8*M` bytes per rank for `M` rows (40,960+32 at `M=4`,
163,840+128 at `M=16`), unless fused with the norm output pass. The zip3
arrays are four strided tensor streams (`sign_mantissa`, `planes`, `prefix`,
`exponents`), so logical row bytes understate cache-line/DRAM traffic.

## Conditions for total improvement and experiment bridge

No speed claim is made from L1/L2. The brief's conditional model is
`1 / (1 - f + f/s + h)` for exposed phase fraction `f` with fixed overlap, or
`c/(b*r)` for complete matched step time. For pruning to improve the complete
decode step, all of these must hold:

1. Summaries are generated at trusted load and remain bound to the exact
   decoded tensor bits (no stale reuse).
2. Valid row/activation fraction is high enough; any out-of-range/nonfinite
   value disables the affected row or the whole batch.
3. Actual skipped fraction `p` exceeds the metadata/activation-summary overhead
   and the cache-line cost of the four strided zip3 streams.
4. Skip logic runs for Consumer A only (`AddMain=false`, normal all-greedy F6
   gate), with skipped-wave initialization and `done_counts` completion intact.
5. Exact greedy token/score/tie/zero/error parity holds on target; sampled and
   mixed paths stay unpruned.
6. Load-time summary generation cost is amortized over enough decode calls, or
   is absorbed by an already required published-bit validation pass.

Precise bridge for the next isolated experiment, named consumer **Consumer A**
(`HeadProjection::prepare` -> `head_gemv_local_argmax` ->
`k_head_gemv_argmax<..., AddMain=false, ...>`):

1. Generate summaries during the existing load-time compressed-weight
   validation; assert summary equality against raw and decoded bits on all
   fixture rows. Keep Markov `AddMain=true` and sampled/mixed consumers
   explicitly disabled until separately certified.
2. Instrument counters for `rows_valid`, `pruned_rows`, per-stream bytes read,
   anchor evaluations, empty blocks, skipped-block completions, and error
   status. Include the adversarial tail, min/max/out-of-range, signed-zero, tie,
   nonfinite, stale-metadata, AddMain, and sampled fixtures.
3. On the approved target protocol (not run here), compare baseline vs pruned
   and metadata-only-control on complete matched work: exact greedy parity,
   sampled bypass, cold/warm complete step elapsed time, and four-dimensional
   metrics (TTFT, decode, prefill if affected, exact lossless parity). Reject
   any candidate that increases complete step time or weakens parity; measure
   load-time summary cost separately from steady-state decode.

## Negative results retained

- Dense same-summary rows provide zero pruning (`visited=N` on all ranks).
- A single shared bonus activation row can disable shared pruning for all rows.
- Removing the `d=2^-10` margin fails the adversarial tail-rounding case.
- Dot-only pruning fails for `AddMain` Markov shape.
- Reusing old summaries causes finite wrong picks and masked nonfinite errors.
- Pruning sampled distributions changes probability mass.
- Skipped blocks/waves require explicit protocol initialization/completion.
- Per-step validation of skipped rows cannot reduce weight bytes.

## Checksums and reproducibility

See `manifest.sha256` in this folder. Reproduce from the repository worktree
with `./work/d156/run.sh`; outputs are `work/d156/results.txt` and
`work/d156/controls.txt`.
